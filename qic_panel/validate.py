"""Independent submission validator.

Re-derives every KPI and ``Q(x)`` from the selected panel CSV and the raw data,
without trusting the solver or the saved metrics.  It fails if the panel is
empty, contains unknown or duplicate probe ids, or exceeds the budget.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from .config import OfficialConfig
from .data import Dataset, load_dataset
from .objective import OfficialObjective


@dataclass
class ValidationReport:
    panel_path: str
    passed: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    terms: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "panel_path": self.panel_path,
            "passed": self.passed,
            "errors": self.errors,
            "warnings": self.warnings,
            "metrics": self.metrics,
            "terms": self.terms,
        }


def read_panel(path: str | Path) -> List[str]:
    """Read probe ids from a CSV with a ``probe_id`` column (or a single column)."""
    path = Path(path)
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header")
        field = "probe_id" if "probe_id" in reader.fieldnames else reader.fieldnames[0]
        ids: List[str] = []
        for row in reader:
            value = (row.get(field) or "").strip()
            if value:
                ids.append(value)
    return ids


def _independent_metrics(
    dataset: Dataset, config: OfficialConfig, selected: Sequence[str]
) -> tuple[Dict[str, float], Dict[str, float]]:
    """Recompute ``Q`` and KPIs from raw values (independent code path)."""
    stats = dataset.stats(ddof=config.std_ddof)
    probes = dataset.probe_by_id
    coverage = dataset.coverage_matrix()
    targets = dataset.targets

    cost = sum(probes[pid].cost for pid in selected)
    cov = {t.target_id: 0 for t in targets}
    for pid in selected:
        for target_id in coverage.get(pid, ()):
            cov[target_id] += 1

    budget_term = config.P_B * max(0.0, cost - config.budget) ** 2
    off_term = config.rho * sum(
        probes[pid].off_target / stats.std_off for pid in selected
    )
    gc_term = config.gamma * sum(
        ((probes[pid].gc - stats.mean_gc) / stats.std_gc) ** 2 for pid in selected
    )
    tm_term = config.tau * sum(
        ((probes[pid].tm - stats.mean_tm) / stats.std_tm) ** 2 for pid in selected
    )
    covered_weight = sum(
        t.clinical_weight * min(1.0, cov[t.target_id]) for t in targets
    )
    reward = -config.alpha * covered_weight
    shaping = config.xi * sum((value - 1.0) ** 2 for value in cov.values())

    terms = {
        "budget": budget_term,
        "off_target": off_term,
        "gc": gc_term,
        "tm": tm_term,
        "coverage_reward": reward,
        "coverage_shaping": shaping,
    }
    total_weight = sum(t.clinical_weight for t in targets)
    n = len(selected)
    metrics = {
        "Q": sum(terms.values()),
        "total_cost": float(cost),
        "budget_usage_pct": 100.0 * cost / config.budget,
        "weighted_coverage_pct": 100.0 * covered_weight / total_weight,
        "covered_weight": float(covered_weight),
        "mean_gc_deviation": (
            sum(abs(probes[pid].gc - stats.mean_gc) for pid in selected) / n
            if n
            else 0.0
        ),
        "mean_tm_deviation": (
            sum(abs(probes[pid].tm - stats.mean_tm) for pid in selected) / n
            if n
            else 0.0
        ),
        "num_probes": float(n),
        "num_targets_covered": float(
            sum(1 for t in targets if cov[t.target_id] >= 1)
        ),
    }
    return metrics, terms


def validate_panel(
    panel: Sequence[str],
    dataset: Dataset,
    config: OfficialConfig | None = None,
    expected: Dict[str, float] | None = None,
) -> ValidationReport:
    config = config or OfficialConfig()
    report = ValidationReport(panel_path="<memory>", passed=True)

    if not panel:
        report.errors.append("panel is empty")
    duplicates = sorted({pid for pid in panel if panel.count(pid) > 1})
    if duplicates:
        report.errors.append(f"duplicate probe ids: {duplicates}")
    unknown = sorted({pid for pid in panel if pid not in dataset.probe_by_id})
    if unknown:
        report.errors.append(f"unknown probe ids: {unknown}")

    if report.errors:
        report.passed = False
        return report

    metrics, terms = _independent_metrics(dataset, config, list(panel))
    report.metrics = metrics
    report.terms = terms

    if metrics["total_cost"] > config.budget + 1e-9:
        report.errors.append(
            f"over budget: cost {metrics['total_cost']} > B {config.budget}"
        )

    # Cross-check against the package evaluator.
    objective = OfficialObjective(dataset, config)
    reference = objective.evaluate(panel)
    if abs(reference.q - metrics["Q"]) > 1e-6:
        report.errors.append(
            f"Q mismatch: independent {metrics['Q']} vs evaluator {reference.q}"
        )
    for key in ("total_cost", "weighted_coverage_pct", "num_probes"):
        if abs(reference.kpis[key] - metrics[key]) > 1e-6:
            report.errors.append(
                f"KPI mismatch for {key}: {metrics[key]} vs {reference.kpis[key]}"
            )

    if expected:
        for key, value in expected.items():
            if key in metrics and abs(float(value) - metrics[key]) > 1e-3:
                report.errors.append(
                    f"saved {key}={value} does not match recomputed {metrics[key]}"
                )

    report.passed = not report.errors
    return report


def validate_panel_file(
    path: str | Path,
    dataset: Dataset,
    config: OfficialConfig | None = None,
    expected: Dict[str, float] | None = None,
) -> ValidationReport:
    panel = read_panel(path)
    report = validate_panel(panel, dataset, config, expected=expected)
    report.panel_path = str(path)
    return report


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, help="selected probes CSV")
    parser.add_argument("--data-dir", default=".", help="directory with the track CSVs")
    parser.add_argument("--config", default=None, help="optional official.json")
    parser.add_argument("--expected", default=None, help="optional summary.json")
    args = parser.parse_args(argv)

    dataset = load_dataset(args.data_dir)
    config = OfficialConfig.from_json(args.config) if args.config else OfficialConfig()
    expected = None
    if args.expected:
        with open(args.expected, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        expected = payload.get("metrics", payload)

    report = validate_panel_file(args.panel, dataset, config, expected=expected)
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(_main())
