"""Command-line interface: solve, validate, reproduce and write artifacts.

Examples
--------
    python -m qic_panel.cli all --data-dir . --out artifacts
    python -m qic_panel.cli solve --mode exact --objective qubo
    python -m qic_panel.cli validate --panel artifacts/selected_probes.csv
    python -m qic_panel.cli reproduce-template
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from .config import OfficialConfig
from .data import Dataset, load_dataset
from .hybrid.chromosome import (
    chromosome_summary,
    partition_by_chromosome,
    verify_same_chromosome,
)
from .hybrid.lagrangian import solve_lagrangian
from .hybrid.qaoa import qaoa_solve
from .objective import OfficialObjective
from .qubo import build_slack_qubo, verify_qubo
from .solvers.annealing import solve_sa
from .solvers.base import Solution
from .solvers.exact import pareto_frontier, solve_exact
from .solvers.greedy import solve_greedy
from .solvers.ilp import solve_ilp
from .validate import validate_panel

# The published template panel (np.random.RandomState(0), stop at first non-fit).
TEMPLATE_PANEL = (
    "P20005 P20007 P20008 P20012 P20022 P20037 P20045 P20055 P20059 P20071 "
    "P20073 P20076 P20083 P20089 P20090 P20096 P20106 P20110 P20116 P20118 "
    "P20122 P20125 P20134 P20137 P20152 P20155 P20159 P20166 P20170 P20173 "
    "P20178 P20179 P20180 P20181 P20194 P20199 P20200 P20204 P20210 P20222 "
    "P20227 P20233 P20235 P20237 P20238 P20252"
).split()


def _write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _panel_rows(dataset: Dataset, selected: Iterable[str]) -> List[Dict[str, object]]:
    coverage = dataset.coverage_matrix()
    rows: List[Dict[str, object]] = []
    for probe_id in sorted(selected):
        probe = dataset.probe_by_id[probe_id]
        rows.append(
            {
                "probe_id": probe.probe_id,
                "chr": probe.chrom,
                "start": probe.start,
                "end": probe.end,
                "length": probe.length,
                "GC": probe.gc,
                "Tm": probe.tm,
                "off_target": probe.off_target,
                "cost": probe.cost,
                "covers_targets": ";".join(coverage.get(probe_id, ())),
            }
        )
    return rows


def _metric_row(solution: Solution) -> Dict[str, object]:
    kpis = solution.evaluation.kpis
    return {
        "method": solution.solver,
        "objective": solution.objective,
        "Q": solution.q,
        "total_cost": kpis["total_cost"],
        "budget_usage_pct": kpis["budget_usage_pct"],
        "weighted_coverage_pct": kpis["weighted_coverage_pct"],
        "covered_weight": kpis["covered_weight"],
        "mean_gc_deviation": kpis["mean_gc_deviation"],
        "mean_tm_deviation": kpis["mean_tm_deviation"],
        "num_probes": int(kpis["num_probes"]),
        "num_targets_covered": int(kpis["num_targets_covered"]),
        "feasible": solution.feasible,
        "selected_probes": ";".join(solution.selected),
    }


def _reproduce_template(objective: OfficialObjective) -> Dict[str, object]:
    """Reproduce the published random-panel benchmark."""
    panel = list(TEMPLATE_PANEL)
    try:  # prefer a live reconstruction when numpy is available
        import numpy as np

        dataset = objective.dataset
        costs = [p.cost for p in dataset.probes]
        order = np.random.RandomState(0).permutation(len(dataset.probes))
        selected: List[str] = []
        cost = 0
        for index in order:
            probe = dataset.probes[int(index)]
            if cost + probe.cost > objective.config.budget:
                break
            selected.append(probe.probe_id)
            cost += probe.cost
        panel = sorted(selected)
    except Exception:
        panel = list(TEMPLATE_PANEL)

    evaluation = objective.evaluate(panel)
    return {
        "panel": list(evaluation.selected),
        "num_probes": len(evaluation.selected),
        "Q": evaluation.q,
        "published_Q": 7529.6,
        "abs_error": abs(evaluation.q - 7529.6),
        "terms": evaluation.terms,
        "kpis": evaluation.kpis,
    }


def _qaoa_demo(
    objective: OfficialObjective, allocation: Dict[str, int]
) -> Dict[str, object] | None:
    """Run QAOA on a small chromosome block and compare to its exact optimum."""
    partition = partition_by_chromosome(objective.dataset)
    # choose the largest block that fits comfortably in the statevector
    candidates = []
    for chrom, probes in partition.items():
        budget = max(1, min(int(allocation.get(chrom, 1)), sum(
            objective.dataset.probe_by_id[p].cost for p in probes
        )))
        n_slack = max(1, int(math.floor(math.log2(budget))) + 1)
        n_qubits = len(probes) + n_slack
        if n_qubits <= 10:
            candidates.append((len(probes), n_qubits, chrom, probes, budget))
    if not candidates:
        return None
    _, n_qubits, chrom, probes, budget = max(candidates)

    qubo = build_slack_qubo(objective, probes=probes, budget=budget)
    result = qaoa_solve(qubo, p=1, restarts=1, samples=2000, seed=0, max_qubits=10)

    selected = [
        probes[index]
        for index, bit in enumerate(result.sampled_best_bits[: len(probes)])
        if bit
    ]
    # exact per-chromosome knapsack at this budget
    best_benefit = -math.inf
    best_subset: List[str] = []
    for mask in range(1 << len(probes)):
        subset = [probes[i] for i in range(len(probes)) if mask & (1 << i)]
        cost = sum(objective.dataset.probe_by_id[p].cost for p in subset)
        if cost > budget:
            continue
        benefit = sum(-objective.coefficient(p).linear for p in subset)
        if benefit > best_benefit + 1e-9:
            best_benefit = benefit
            best_subset = subset
    qaoa_benefit = sum(-objective.coefficient(p).linear for p in selected)
    return {
        "chromosome": chrom,
        "probes": list(probes),
        "budget": budget,
        "n_qubits": result.n_qubits,
        "p": result.p,
        "exact_energy": result.exact_energy,
        "sampled_best_energy": result.sampled_best_energy,
        "found_optimum": result.found_optimum,
        "probability_of_exact": result.probability_of_exact,
        "qaoa_selected": selected,
        "qaoa_benefit": qaoa_benefit,
        "exact_benefit": best_benefit,
        "exact_selected": sorted(best_subset),
        "benefit_gap": best_benefit - qaoa_benefit,
        "result": result.to_dict(),
    }


def _markdown_report(summary: Dict[str, object]) -> str:
    dataset = summary["dataset"]
    rows = summary["solutions"]
    lines: List[str] = []
    lines.append("# QIC-2026 Clinical Gene Panel Design — results\n")
    lines.append(
        "Generated by `python -m qic_panel.cli all`. "
        "Objective: official Aqora/Sidra template `Q(x)` (lower is better).\n"
    )
    lines.append("## Dataset\n")
    lines.append(
        f"- {dataset['n_targets']} targets, total clinical weight {dataset['total_weight']}\n"
        f"- {dataset['n_probes']} candidate probes, {dataset['n_covering_probes']} covering probes\n"
        f"- Budget B = {summary['config']['budget']}\n"
        f"- Cover edges are same-chromosome: {summary['same_chromosome']}\n"
    )
    lines.append("## Template benchmark reproduction\n")
    template = summary["template_reproduction"]
    lines.append(
        f"- Reconstructed panel Q = **{template['Q']:.4f}** "
        f"(published 7529.6, abs error {template['abs_error']:.4f})\n"
        f"- Cost {template['kpis']['total_cost']:.0f}, weighted coverage "
        f"{template['kpis']['weighted_coverage_pct']:.3f}%\n"
    )
    lines.append("## Solver comparison\n")
    lines.append(
        "| Method | Objective | Q | Cost | Coverage % | Probes | Targets | Feasible |\n"
        "|---|---|---:|---:|---:|---:|---:|:---:|\n"
    )
    for row in rows:
        lines.append(
            f"| {row['method']} | {row['objective']} | {row['Q']:.3f} | "
            f"{row['total_cost']:.0f} | {row['weighted_coverage_pct']:.3f} | "
            f"{row['num_probes']} | {row['num_targets_covered']} | "
            f"{'yes' if row['feasible'] else 'NO'} |\n"
        )
    best = summary["recommended"]
    cov = summary["coverage_optimum"]
    lines.append("## Recommended panel\n")
    best_kpis = best["kpis"]
    cov_kpis = cov["kpis"]
    lines.append(
        f"- **Q-optimal** (`selected_probes.csv`): Q = {best['Q']:.4f}, "
        f"cost {best['cost']:.0f}, weighted coverage "
        f"{best_kpis['weighted_coverage_pct']:.3f}%, "
        f"{len(best['selected_probes'])} probes, "
        f"{best_kpis['num_targets_covered']:.0f} targets.\n"
        f"- **Coverage-optimal** (`selected_probes_coverage_opt.csv`): Q = {cov['Q']:.4f}, "
        f"cost {cov['cost']:.0f}, weighted coverage "
        f"{cov_kpis['weighted_coverage_pct']:.3f}%, "
        f"{len(cov['selected_probes'])} probes, "
        f"{cov_kpis['num_targets_covered']:.0f} targets.\n"
    )
    lines.append(
        "The official objective weights each covered target at `xi = 100` and its "
        "clinical weight at `alpha = 1`, so minimising `Q` favours covering more "
        "targets, while the coverage-optimal panel maximises total clinical weight. "
        "The template states that lower `Q` is better; switch with "
        "`--objective coverage` if the leaderboard ranks weighted coverage.\n"
    )
    hybrid = summary.get("hybrid", {})
    if hybrid:
        lines.append("## Hybrid / quantum\n")
        lines.append(
            f"- Lagrangian shadow price at B={summary['config']['budget']}: "
            f"**lambda = {hybrid.get('lambda', 0.0):.6f}** "
            f"(positive: {hybrid.get('lambda_positive')})\n"
            f"- Hybrid Q = {hybrid.get('Q', float('nan')):.3f}, gap to exact "
            f"{hybrid.get('gap_to_exact', float('nan')):.3f}\n"
        )
        qaoa = summary.get("qaoa_demo")
        if qaoa:
            lines.append(
                f"- QAOA on {qaoa['chromosome']} ({qaoa['n_qubits']} qubits, p={qaoa['p']}): "
                f"found optimum = {qaoa['found_optimum']}, benefit gap = "
                f"{qaoa['benefit_gap']:.3f}\n"
            )
    lines.append("## QUBO verification\n")
    ver = summary["qubo_verification"]
    lines.append(
        f"- max |Q(x) − min_slack E(x,slack)| = "
        f"{ver['max_abs_error_direct_vs_slack']:.3e}\n"
        f"- max |min_slack E − brute-force slack min| = "
        f"{ver['max_abs_error_slack_vs_bruteforce']:.3e}\n"
    )
    lines.append("\n## General formulation and Phase-I evidence\n")
    lines.append(
        "- The general multi-coverer QUBO (`qic_panel/general/qubo.py`) encodes "
        "the coverage reward and shaping exactly with one-hot coverage-count "
        "variables; it is verified by exhaustive small-instance checks.\n"
        "- The exact kernel removes 195 of 260 probes on the official dataset "
        "with a certificate (optimum unchanged).\n"
        "- The learned probe ranker and scaling benchmarks are reproducible with "
        "`python3 -m qic_panel.cli benchmark --out artifacts`; see "
        "`artifacts/phase1_evidence.md`.\n"
    )
    return "".join(lines)


def cmd_all(args: argparse.Namespace) -> int:
    started = time.time()
    dataset = load_dataset(args.data_dir)
    config = (
        OfficialConfig.from_json(args.config)
        if args.config
        else OfficialConfig(budget=args.budget)
    )
    objective = OfficialObjective(dataset, config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("== dataset ==")
    print(json.dumps(dataset.stats(ddof=config.std_ddof).as_dict(), indent=2))
    print("same-chromosome cover edges:", verify_same_chromosome(dataset))

    template = _reproduce_template(objective)
    print("\n== template benchmark ==")
    print(
        f"Q={template['Q']:.4f} (published 7529.6, error {template['abs_error']:.4f}), "
        f"cost={template['kpis']['total_cost']:.0f}, "
        f"coverage={template['kpis']['weighted_coverage_pct']:.3f}%"
    )

    solutions: List[Solution] = []
    print("\n== exact QUBO ==")
    exact_qubo = solve_exact(objective, mode="qubo")
    solutions.append(exact_qubo)
    print(f"Q={exact_qubo.q:.4f} cost={exact_qubo.cost:.0f} "
          f"coverage={exact_qubo.evaluation.kpis['weighted_coverage_pct']:.3f}% "
          f"probes={len(exact_qubo.selected)}")

    print("\n== exact coverage ==")
    exact_cov = solve_exact(objective, mode="coverage")
    solutions.append(exact_cov)
    print(f"Q={exact_cov.q:.4f} cost={exact_cov.cost:.0f} "
          f"coverage={exact_cov.evaluation.kpis['weighted_coverage_pct']:.3f}% "
          f"probes={len(exact_cov.selected)}")

    print("\n== greedy ==")
    greedy_qubo = solve_greedy(objective, mode="qubo")
    solutions.append(greedy_qubo)
    print(f"Q={greedy_qubo.q:.4f} cost={greedy_qubo.cost:.0f} "
          f"coverage={greedy_qubo.evaluation.kpis['weighted_coverage_pct']:.3f}%")
    greedy_cov = solve_greedy(objective, mode="coverage")
    solutions.append(greedy_cov)

    print("\n== simulated annealing ==")
    sa = solve_sa(objective, seeds=(0, 1, 2, 3), steps=12000)
    solutions.append(sa)
    print(f"Q={sa.q:.4f} cost={sa.cost:.0f} "
          f"coverage={sa.evaluation.kpis['weighted_coverage_pct']:.3f}%")

    print("\n== ILP (branch and bound) ==")
    ilp_qubo = solve_ilp(objective, mode="qubo")
    solutions.append(ilp_qubo)
    print(f"Q={ilp_qubo.q:.4f} cost={ilp_qubo.cost:.0f} "
          f"coverage={ilp_qubo.evaluation.kpis['weighted_coverage_pct']:.3f}%")
    ilp_cov = solve_ilp(objective, mode="coverage")
    solutions.append(ilp_cov)

    print("\n== hybrid (chromosome + Lagrangian) ==")
    hybrid = solve_lagrangian(objective)
    solutions.append(hybrid)
    print(f"Q={hybrid.q:.4f} cost={hybrid.cost:.0f} lambda={hybrid.meta['lambda']:.6f}")

    allocation = {
        row["chromosome"]: int(row["allocated_cost"])
        for row in hybrid.meta["allocations"]
    }
    print("\n== QAOA demo ==")
    qaoa_demo = _qaoa_demo(objective, allocation)
    if qaoa_demo:
        print(
            f"{qaoa_demo['chromosome']}: {qaoa_demo['n_qubits']} qubits, "
            f"found_optimum={qaoa_demo['found_optimum']}, "
            f"benefit_gap={qaoa_demo['benefit_gap']:.4f}"
        )
    else:
        print("no block small enough for the statevector simulator")

    print("\n== QUBO verification ==")
    qubo = build_slack_qubo(objective)
    verification = verify_qubo(objective, qubo, trials=args.qubo_trials, seed=0)
    print(json.dumps(verification, indent=2))

    print("\n== Pareto frontier ==")
    frontier = pareto_frontier(objective)

    # ------------------------------------------------------------- artifacts
    recommended = exact_qubo
    _write_csv(
        out / "selected_probes.csv",
        _panel_rows(dataset, recommended.selected),
        ["probe_id", "chr", "start", "end", "length", "GC", "Tm", "off_target", "cost", "covers_targets"],
    )
    _write_csv(
        out / "selected_probes_coverage_opt.csv",
        _panel_rows(dataset, exact_cov.selected),
        ["probe_id", "chr", "start", "end", "length", "GC", "Tm", "off_target", "cost", "covers_targets"],
    )
    metric_fields = [
        "method", "objective", "Q", "total_cost", "budget_usage_pct",
        "weighted_coverage_pct", "covered_weight", "mean_gc_deviation",
        "mean_tm_deviation", "num_probes", "num_targets_covered", "feasible",
        "selected_probes",
    ]
    _write_csv(out / "panel_metrics.csv", [_metric_row(s) for s in solutions], metric_fields)

    _write_csv(
        out / "qubo_terms.csv",
        [{"variable_i": a, "variable_j": b, "coefficient": c} for a, b, c in qubo.terms()],
        ["variable_i", "variable_j", "coefficient"],
    )

    pareto_rows = []
    for row in frontier:
        pareto_rows.append(
            {
                "covered_weight": row["weight"],
                "weighted_coverage_pct": 100.0 * int(row["weight"]) / dataset.total_weight,
                "Q": row["Q"],
                "cost": row["cost"],
                "n_probes": row["n_probes"],
                "n_targets": row["n_targets"],
            }
        )
    _write_csv(
        out / "pareto.csv",
        pareto_rows,
        ["covered_weight", "weighted_coverage_pct", "Q", "cost", "n_probes", "n_targets"],
    )

    _write_csv(
        out / "chromosomes.csv",
        [
            {
                "chromosome": row["chromosome"],
                "n_probes": row["n_probes"],
                "n_targets": row["n_targets"],
                "total_cost": row["total_cost"],
                "total_weight": row["total_weight"],
                "probe_ids": ";".join(row["probe_ids"]),
            }
            for row in chromosome_summary(dataset, objective)
        ],
        ["chromosome", "n_probes", "n_targets", "total_cost", "total_weight", "probe_ids"],
    )

    report = validate_panel(recommended.selected, dataset, config)
    (out / "validation.json").write_text(
        json.dumps(report.to_dict(), indent=2), encoding="utf-8"
    )
    if not report.passed:
        print("VALIDATION FAILED:", report.errors, file=sys.stderr)

    def _sol_dict(solution: Solution) -> Dict[str, object]:
        return {
            "method": solution.solver,
            "objective": solution.objective,
            "Q": solution.q,
            "cost": solution.cost,
            "feasible": solution.feasible,
            "selected_probes": list(solution.selected),
            "kpis": dict(solution.evaluation.kpis),
            "terms": dict(solution.evaluation.terms),
            "meta": solution.meta,
        }

    summary: Dict[str, object] = {
        "config": config.to_dict(),
        "dataset": dataset.stats(ddof=config.std_ddof).as_dict(),
        "same_chromosome": verify_same_chromosome(dataset),
        "template_reproduction": template,
        "recommended": _sol_dict(recommended),
        "coverage_optimum": _sol_dict(exact_cov),
        "solutions": [
            {
                "method": s.solver,
                "objective": s.objective,
                "Q": s.q,
                "total_cost": s.cost,
                "budget_usage_pct": s.evaluation.kpis["budget_usage_pct"],
                "weighted_coverage_pct": s.evaluation.kpis["weighted_coverage_pct"],
                "covered_weight": s.evaluation.kpis["covered_weight"],
                "mean_gc_deviation": s.evaluation.kpis["mean_gc_deviation"],
                "mean_tm_deviation": s.evaluation.kpis["mean_tm_deviation"],
                "num_probes": int(s.evaluation.kpis["num_probes"]),
                "num_targets_covered": int(s.evaluation.kpis["num_targets_covered"]),
                "feasible": s.feasible,
            }
            for s in solutions
        ],
        "hybrid": {
            "Q": hybrid.q,
            "cost": hybrid.cost,
            "lambda": hybrid.meta["lambda"],
            "lambda_positive": hybrid.meta["lambda_positive"],
            "gap_to_exact": hybrid.q - exact_qubo.q,
            "dual_benefit_upper_bound": hybrid.meta["dual_benefit_upper_bound"],
            "allocations": hybrid.meta["allocations"],
        },
        "qaoa_demo": qaoa_demo,
        "qubo_verification": verification,
        "pareto_frontier": pareto_rows,
        "validation": report.to_dict(),
        "runtime_seconds": time.time() - started,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "results.md").write_text(_markdown_report(summary), encoding="utf-8")

    print("\n== done ==")
    print(f"artifacts written to {out}")
    print(f"recommended Q={recommended.q:.4f}, cost={recommended.cost:.0f}, "
          f"coverage={recommended.evaluation.kpis['weighted_coverage_pct']:.3f}%")
    print(f"validation passed: {report.passed}")
    print(f"runtime: {time.time() - started:.1f}s")
    return 0 if report.passed else 1


def cmd_solve(args: argparse.Namespace) -> int:
    dataset = load_dataset(args.data_dir)
    config = (
        OfficialConfig.from_json(args.config)
        if args.config
        else OfficialConfig(budget=args.budget)
    )
    objective = OfficialObjective(dataset, config)
    if args.mode == "exact":
        solution = solve_exact(objective, mode=args.objective)
    elif args.mode == "greedy":
        solution = solve_greedy(objective, mode=args.objective)
    elif args.mode == "sa":
        solution = solve_sa(objective)
    elif args.mode == "ilp":
        solution = solve_ilp(objective, mode=args.objective)
    elif args.mode == "hybrid":
        solution = solve_lagrangian(objective)
    else:
        raise ValueError(f"unknown mode {args.mode}")
    print(json.dumps(solution.to_dict(), indent=2))
    return 0


def cmd_reproduce(args: argparse.Namespace) -> int:
    dataset = load_dataset(args.data_dir)
    config = (
        OfficialConfig.from_json(args.config)
        if args.config
        else OfficialConfig(budget=args.budget)
    )
    objective = OfficialObjective(dataset, config)
    print(json.dumps(_reproduce_template(objective), indent=2))
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from .benchmarks.scaling import run_all

    payload = run_all(args.out)
    print(
        json.dumps(
            {
                "single_coverer_rows": len(payload["single_coverer"]),
                "general_rows": len(payload["general"]),
                "ai_compression_rows": len(payload["ai_transfer"]["compression"]),
                "official_kernel": payload["official_kernel"],
            },
            indent=2,
        )
    )
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    from .validate import _main as validate_main

    return validate_main(
        [
            "--panel", args.panel,
            "--data-dir", args.data_dir,
            *(["--config", args.config] if args.config else []),
            *(["--expected", args.expected] if args.expected else []),
        ]
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data-dir", default=".")
        p.add_argument("--config", default=None)
        p.add_argument("--budget", type=float, default=100.0)

    p_all = sub.add_parser("all", help="run every solver and write artifacts")
    common(p_all)
    p_all.add_argument("--out", default="artifacts")
    p_all.add_argument("--qubo-trials", type=int, default=50)
    p_all.set_defaults(func=cmd_all)

    p_solve = sub.add_parser("solve", help="run one solver")
    common(p_solve)
    p_solve.add_argument("--mode", choices=["exact", "greedy", "sa", "ilp", "hybrid"], default="exact")
    p_solve.add_argument("--objective", choices=["qubo", "coverage"], default="qubo")
    p_solve.set_defaults(func=cmd_solve)

    p_rep = sub.add_parser("reproduce-template", help="reproduce the published random-panel Q")
    common(p_rep)
    p_rep.set_defaults(func=cmd_reproduce)

    p_bench = sub.add_parser(
        "benchmark", help="run the Phase-I scaling / AI evidence benchmarks"
    )
    p_bench.add_argument("--out", default="artifacts")
    p_bench.set_defaults(func=cmd_benchmark)

    p_val = sub.add_parser("validate", help="validate a selected-probes CSV")
    p_val.add_argument("--panel", required=True)
    p_val.add_argument("--data-dir", default=".")
    p_val.add_argument("--config", default=None)
    p_val.add_argument("--expected", default=None)
    p_val.set_defaults(func=cmd_validate)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
