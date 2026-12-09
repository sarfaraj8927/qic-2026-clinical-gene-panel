"""Lagrangian budget allocation across chromosomes.

The budget is the only coupling between chromosome blocks.  For a shadow price
``lambda >= 0`` each chromosome chooses the cost ``c_k`` that maximises
``benefit_k(c) - lambda*c``; the coordinator bisects ``lambda`` until the
allocated cost fits the budget.  At ``B = 100`` the budget is binding, so
``lambda > 0`` — unlike the original framework, whose ``B = 155`` made the
constraint non-binding and left ``lambda = 0``.

This is a resource-allocation decomposition, not a proof of optimality.  The
Lagrangian dual value is reported as an upper bound and the gap to the exact
knapsack optimum is measured honestly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from ..objective import OfficialObjective
from ..solvers.base import Solution
from .chromosome import partition_by_chromosome

EPS = 1e-9


@dataclass(frozen=True)
class ChromosomeTable:
    chromosome: str
    probe_ids: Tuple[str, ...]
    # at_most[c] = (best benefit with cost <= c, tuple of probe ids)
    at_most: Tuple[Tuple[float, Tuple[str, ...]], ...]
    total_cost: int

    def choose(self, lam: float) -> Tuple[int, float, Tuple[str, ...]]:
        """Return ``(cost, benefit - lam*cost, subset)`` maximising the Lagrangian."""
        best = None
        for cost, (benefit, subset) in enumerate(self.at_most):
            value = benefit - lam * cost
            key = (value, cost, -len(subset), subset)
            if best is None or key > best[0]:
                best = (key, cost, value, subset)
        assert best is not None
        return best[1], best[2], best[3]

    def max_ratio(self) -> float:
        ratio = 0.0
        for cost, (benefit, _) in enumerate(self.at_most):
            if cost > 0:
                ratio = max(ratio, benefit / cost)
        return ratio


def _build_table(objective: OfficialObjective, chromosome: str, probe_ids: Sequence[str]) -> ChromosomeTable:
    items = [(pid, objective.coefficient(pid)) for pid in probe_ids]
    n = len(items)
    total_cost = sum(coeff.cost for _, coeff in items)
    # exact best subset for each exact cost
    exact: Dict[int, Tuple[float, Tuple[str, ...]]] = {}
    for mask in range(1 << n):
        cost = 0
        benefit = 0.0
        subset: List[str] = []
        for bit, (pid, coeff) in enumerate(items):
            if mask & (1 << bit):
                cost += coeff.cost
                benefit += -coeff.linear  # benefit = -a_p
                subset.append(pid)
        subset_t = tuple(sorted(subset))
        current = exact.get(cost)
        if (
            current is None
            or benefit > current[0] + EPS
            or (abs(benefit - current[0]) <= EPS and len(subset_t) < len(current[1]))
            or (
                abs(benefit - current[0]) <= EPS
                and len(subset_t) == len(current[1])
                and subset_t < current[1]
            )
        ):
            exact[cost] = (benefit, subset_t)

    at_most: List[Tuple[float, Tuple[str, ...]]] = []
    running: Tuple[float, Tuple[str, ...]] = (0.0, ())
    for cost in range(total_cost + 1):
        candidate = exact.get(cost)
        if candidate is not None and candidate[0] > running[0] + EPS:
            running = candidate
        at_most.append(running)
    return ChromosomeTable(
        chromosome=chromosome,
        probe_ids=tuple(probe_ids),
        at_most=tuple(at_most),
        total_cost=total_cost,
    )


def build_tables(objective: OfficialObjective) -> List[ChromosomeTable]:
    partition = partition_by_chromosome(objective.dataset)
    return [
        _build_table(objective, chrom, probe_ids)
        for chrom, probe_ids in partition.items()
    ]


def _allocate(tables: Sequence[ChromosomeTable], lam: float) -> Tuple[int, List[Tuple[str, ...]]]:
    total = 0
    chosen: List[Tuple[str, ...]] = []
    for table in tables:
        cost, _, subset = table.choose(lam)
        total += cost
        chosen.append(subset)
    return total, chosen


def solve_lagrangian(
    objective: OfficialObjective,
    budget: float | None = None,
    iterations: int = 80,
    repair: bool = True,
) -> Solution:
    budget = objective.config.budget if budget is None else float(budget)
    tables = build_tables(objective)

    # Bisect for the smallest lambda whose allocated cost fits the budget.
    lo = 0.0
    hi = max(table.max_ratio() for table in tables) + 1.0
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        total, _ = _allocate(tables, mid)
        if total > budget + EPS:
            lo = mid
        else:
            hi = mid
    lam = hi
    allocated_cost, chosen_subsets = _allocate(tables, lam)

    selected = set()
    for subset in chosen_subsets:
        selected.update(subset)

    # Lagrangian dual upper bound on the achievable benefit.
    dual = lam * budget
    for table in tables:
        _, value, _ = table.choose(lam)
        dual += value

    if repair:
        selected = _repair(objective, selected, budget)

    selected_t = tuple(sorted(selected))
    evaluation = objective.evaluate(selected_t)
    return Solution(
        solver="chromosome-lagrangian",
        objective="qubo",
        evaluation=evaluation,
        meta={
            "method": "chromosome decomposition + Lagrangian budget allocation",
            "lambda": lam,
            "lambda_positive": lam > 0.0,
            "allocated_cost": allocated_cost,
            "actual_cost": evaluation.cost,
            "dual_benefit_upper_bound": dual,
            "repair": repair,
            "allocations": [
                {
                    "chromosome": table.chromosome,
                    "n_probes": len(table.probe_ids),
                    "allocated_cost": table.choose(lam)[0],
                    "selected": list(table.choose(lam)[2]),
                }
                for table in tables
            ],
        },
    )


def _repair(
    objective: OfficialObjective, selected: set[str], budget: float
) -> set[str]:
    """Make the panel feasible and spend leftover budget greedily.

    Only feasible additions are considered, so the linear form of ``Q`` is
    exact and every candidate is evaluated in O(1).
    """
    dataset = objective.dataset
    selected = set(selected)
    costs = {pid: dataset.probe_by_id[pid].cost for pid in dataset.covering_probe_ids()}
    linear = {
        pid: objective.coefficient(pid).linear
        for pid in dataset.covering_probe_ids()
    }
    constant = objective.linear_constant()
    cost = sum(costs[pid] for pid in selected)

    # Remove the worst benefit/cost probes if the allocation overspent.
    while cost > budget and selected:
        worst = min(
            selected,
            key=lambda pid: ((-linear[pid]) / costs[pid], pid),
        )
        selected.remove(worst)
        cost -= costs[worst]

    q = constant + sum(linear[pid] for pid in selected)

    # Add remaining covering probes while they fit and improve Q.
    remaining = [pid for pid in dataset.covering_probe_ids() if pid not in selected]
    remaining.sort(key=lambda pid: (-((-linear[pid]) / costs[pid]), pid))
    improved = True
    while improved:
        improved = False
        for pid in remaining:
            if pid in selected:
                continue
            if cost + costs[pid] > budget:
                continue
            if q + linear[pid] < q - EPS:
                selected.add(pid)
                cost += costs[pid]
                q += linear[pid]
                improved = True
                break
    return selected
