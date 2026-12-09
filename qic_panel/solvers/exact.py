"""Exact classical ground truth: dynamic programming over the knapsack.

Because each target has exactly one covering probe, the 80 targets are
partitioned among the 65 covering probes.  Selecting probes therefore adds
disjoint coverage, and the official objective reduces to a 0/1 knapsack:

* ``QUBO`` mode maximises ``benefit_p = alpha*W_p + xi*n_p - quality_p``
  and then minimises
  ``Q = xi*T - benefit + P_B * max(0, cost - B)**2`` over every achievable cost.
* ``coverage`` mode maximises the weighted coverage ``sum W_p`` subject to
  ``cost <= B`` and breaks ties by the QUBO benefit.

Both are solved exactly by DP (65 items, capacity <= 155).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

from ..objective import OfficialObjective
from .base import Solution

EPS = 1e-9
NEG_INF = -math.inf


@dataclass(frozen=True)
class Item:
    probe_id: str
    cost: int
    weight: int
    n_targets: int
    quality: float
    benefit: float


def build_items(objective: OfficialObjective) -> List[Item]:
    """Covering probes only, sorted by ``probe_id`` for determinism."""
    items: List[Item] = []
    for probe_id in objective.dataset.covering_probe_ids():
        coeff = objective.coefficient(probe_id)
        items.append(
            Item(
                probe_id=probe_id,
                cost=coeff.cost,
                weight=coeff.weight,
                n_targets=coeff.n_targets,
                quality=coeff.quality,
                benefit=(
                    objective.config.alpha * coeff.weight
                    + objective.config.xi * coeff.n_targets
                    - coeff.quality
                ),
            )
        )
    return items


def _prefer(cand_set: Tuple[int, ...], best_set: Tuple[int, ...]) -> bool:
    """Deterministic tie-break: fewer probes, then lexicographic order."""
    if best_set is None:
        return True
    if len(cand_set) != len(best_set):
        return len(cand_set) < len(best_set)
    return cand_set < best_set


def _qubo_value(objective: OfficialObjective, cost: int, benefit: float) -> float:
    return (
        objective.linear_constant()
        - benefit
        + objective.config.P_B * max(0.0, cost - objective.config.budget) ** 2
    )


def solve_exact(
    objective: OfficialObjective,
    mode: str = "qubo",
    budget: float | None = None,
) -> Solution:
    """Solve the reduced problem exactly.

    ``mode='qubo'`` returns the panel minimising the official ``Q(x)`` (including
    the budget penalty, so over-budget panels are considered and rejected).
    ``mode='coverage'`` returns the panel maximising weighted coverage under
    ``cost <= B``, with ties broken by ``Q``.
    """
    if mode not in ("qubo", "coverage"):
        raise ValueError("mode must be 'qubo' or 'coverage'")
    budget = objective.config.budget if budget is None else float(budget)
    items = build_items(objective)
    total_cost = sum(item.cost for item in items)

    if mode == "qubo":
        max_cost = total_cost
        best_val = [NEG_INF] * (max_cost + 1)
        best_set: List[Tuple[int, ...] | None] = [None] * (max_cost + 1)
        best_val[0] = 0.0
        best_set[0] = ()
        for idx, item in enumerate(items):
            for cost in range(max_cost, item.cost - 1, -1):
                prev = best_set[cost - item.cost]
                if prev is None:
                    continue
                cand_val = best_val[cost - item.cost] + item.benefit
                cand_set = prev + (idx,)
                if cand_val > best_val[cost] + EPS:
                    best_val[cost] = cand_val
                    best_set[cost] = cand_set
                elif abs(cand_val - best_val[cost]) <= EPS and _prefer(
                    cand_set, best_set[cost]
                ):
                    best_set[cost] = cand_set

        best = None
        for cost in range(max_cost + 1):
            if best_set[cost] is None:
                continue
            q = _qubo_value(objective, cost, best_val[cost])
            key = (q, cost, len(best_set[cost]), best_set[cost])
            if best is None or key < best[0]:
                best = (key, cost, best_val[cost], best_set[cost])
        assert best is not None
        _, cost, benefit, chosen = best
        selected = tuple(items[i].probe_id for i in chosen)
        evaluation = objective.evaluate(selected)
        return Solution(
            solver="exact-dp",
            objective="qubo",
            evaluation=evaluation,
            meta={
                "method": "0/1 knapsack dynamic programming",
                "dp_cost": cost,
                "dp_benefit": benefit,
                "optimality": "proven exact",
            },
        )

    # coverage mode: maximise (weight, benefit) with cost <= B
    max_cost = int(math.floor(budget))
    best_w = [NEG_INF] * (max_cost + 1)
    best_b = [NEG_INF] * (max_cost + 1)
    best_set: List[Tuple[int, ...] | None] = [None] * (max_cost + 1)
    best_w[0] = 0.0
    best_b[0] = 0.0
    best_set[0] = ()
    for idx, item in enumerate(items):
        if item.cost > max_cost:
            continue
        for cost in range(max_cost, item.cost - 1, -1):
            prev = best_set[cost - item.cost]
            if prev is None:
                continue
            cand_w = best_w[cost - item.cost] + item.weight
            cand_b = best_b[cost - item.cost] + item.benefit
            cand_set = prev + (idx,)
            better = False
            if cand_w > best_w[cost] + EPS:
                better = True
            elif abs(cand_w - best_w[cost]) <= EPS:
                if cand_b > best_b[cost] + EPS:
                    better = True
                elif abs(cand_b - best_b[cost]) <= EPS and _prefer(
                    cand_set, best_set[cost]
                ):
                    better = True
            if better:
                best_w[cost] = cand_w
                best_b[cost] = cand_b
                best_set[cost] = cand_set

    best = None
    for cost in range(max_cost + 1):
        if best_set[cost] is None:
            continue
        key = (-best_w[cost], -best_b[cost], cost, len(best_set[cost]), best_set[cost])
        if best is None or key < best[0]:
            best = (key, cost, best_w[cost], best_b[cost], best_set[cost])
    assert best is not None
    _, cost, weight, benefit, chosen = best
    selected = tuple(items[i].probe_id for i in chosen)
    evaluation = objective.evaluate(selected)
    return Solution(
        solver="exact-dp",
        objective="coverage",
        evaluation=evaluation,
        meta={
            "method": "0/1 knapsack dynamic programming",
            "dp_cost": cost,
            "dp_weight": weight,
            "dp_benefit": benefit,
            "optimality": "proven exact for weighted coverage under budget",
        },
    )


def min_q_by_weight(
    objective: OfficialObjective, budget: float | None = None
) -> Dict[int, Dict[str, object]]:
    """For every achievable weighted coverage ``W``, the minimum ``Q``.

    DP state is ``(cost, weight) -> max benefit``.  This is exact because both
    cost and covered weight are additive over the disjoint covering probes.
    """
    budget = objective.config.budget if budget is None else float(budget)
    items = build_items(objective)
    total_cost = sum(item.cost for item in items)
    max_weight = sum(item.weight for item in items)

    # dp[cost][weight] = (benefit, chosen tuple)
    dp: List[List[Tuple[float, Tuple[int, ...]] | None]] = [
        [None] * (max_weight + 1) for _ in range(total_cost + 1)
    ]
    dp[0][0] = (0.0, ())
    for idx, item in enumerate(items):
        for cost in range(total_cost, item.cost - 1, -1):
            prev_row = dp[cost - item.cost]
            row = dp[cost]
            for weight in range(max_weight, item.weight - 1, -1):
                prev = prev_row[weight - item.weight]
                if prev is None:
                    continue
                cand_benefit = prev[0] + item.benefit
                cand_set = prev[1] + (idx,)
                current = row[weight]
                if current is None or cand_benefit > current[0] + EPS or (
                    abs(cand_benefit - current[0]) <= EPS
                    and _prefer(cand_set, current[1])
                ):
                    row[weight] = (cand_benefit, cand_set)

    result: Dict[int, Dict[str, object]] = {}
    for weight in range(max_weight + 1):
        best = None
        for cost in range(total_cost + 1):
            cell = dp[cost][weight]
            if cell is None:
                continue
            benefit, chosen = cell
            q = _qubo_value(objective, cost, benefit)
            key = (q, cost, len(chosen), chosen)
            if best is None or key < best[0]:
                best = (key, cost, benefit, chosen)
        if best is not None:
            _, cost, benefit, chosen = best
            selected = tuple(items[i].probe_id for i in chosen)
            result[weight] = {
                "weight": weight,
                "Q": _qubo_value(objective, cost, benefit),
                "cost": cost,
                "benefit": benefit,
                "n_probes": len(chosen),
                "n_targets": sum(items[i].n_targets for i in chosen),
                "selected": selected,
            }
    return result


def pareto_frontier(
    objective: OfficialObjective, budget: float | None = None
) -> List[Dict[str, object]]:
    """Non-dominated ``(weighted coverage, Q)`` points under ``cost <= B``.

    A point is kept if no other feasible point has both weakly larger coverage
    and weakly smaller ``Q``.
    """
    budget = objective.config.budget if budget is None else float(budget)
    table = min_q_by_weight(objective, budget=budget)
    feasible = [
        row
        for row in table.values()
        if float(row["cost"]) <= budget + 1e-9
    ]
    feasible.sort(key=lambda row: (int(row["weight"]), float(row["Q"])))
    frontier: List[Dict[str, object]] = []
    best_q = math.inf
    # walk coverage descending; keep strictly improving Q
    for row in sorted(feasible, key=lambda r: -int(r["weight"])):
        if float(row["Q"]) < best_q - EPS:
            frontier.append(row)
            best_q = float(row["Q"])
    frontier.sort(key=lambda row: int(row["weight"]))
    return frontier
