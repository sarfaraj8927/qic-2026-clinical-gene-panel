"""ILP-style exact solver via branch and bound.

This replaces the broken branch ILP, which enforced ``A x >= 1`` for *every*
target and therefore returned an empty panel whenever ``B < 155``.  The only
constraint here is the real one::

    sum_p cost_p x_p <= B

The 0/1 knapsack is solved exactly with a depth-first branch-and-bound using
the fractional-knapsack upper bound.  It is independent of the DP in
:mod:`qic_panel.solvers.exact`, so the two provide a cross-check.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from ..objective import OfficialObjective
from .base import Solution
from .exact import Item, build_items

EPS = 1e-9
BIG = 1_000_000.0  # > maximum possible benefit; used to lexicographically encode (W, benefit)


def solve_ilp(
    objective: OfficialObjective,
    mode: str = "qubo",
    budget: float | None = None,
) -> Solution:
    if mode not in ("qubo", "coverage"):
        raise ValueError("mode must be 'qubo' or 'coverage'")
    budget = objective.config.budget if budget is None else float(budget)
    items = build_items(objective)

    if mode == "qubo":
        value = lambda item: item.benefit
        scale = 1.0
    else:
        value = lambda item: item.weight * BIG + item.benefit
        scale = BIG

    order = sorted(
        items,
        key=lambda item: (
            -(value(item) / item.cost) if item.cost else -math.inf,
            item.probe_id,
        ),
    )

    best_value = -math.inf
    best_set: Tuple[int, ...] = ()
    n = len(order)

    def bound(idx: int, remaining: float, value_so_far: float) -> float:
        ub = value_so_far
        for j in range(idx, n):
            item = order[j]
            if item.cost <= remaining:
                ub += value(item)
                remaining -= item.cost
            else:
                if item.cost:
                    ub += value(item) * remaining / item.cost
                break
        return ub

    def prefer(cand: Tuple[int, ...], incumbent: Tuple[int, ...]) -> bool:
        if not incumbent:
            return True
        if len(cand) != len(incumbent):
            return len(cand) < len(incumbent)
        return cand < incumbent

    def dfs(idx: int, remaining: float, value_so_far: float, chosen: Tuple[int, ...]) -> None:
        nonlocal best_value, best_set
        if value_so_far > best_value + EPS or (
            abs(value_so_far - best_value) <= EPS and prefer(chosen, best_set)
        ):
            best_value = value_so_far
            best_set = chosen
        if idx >= n:
            return
        if bound(idx, remaining, value_so_far) <= best_value + EPS:
            return
        item = order[idx]
        if item.cost <= remaining:
            dfs(idx + 1, remaining - item.cost, value_so_far + value(item), chosen + (idx,))
        dfs(idx + 1, remaining, value_so_far, chosen)

    dfs(0, budget, 0.0, ())

    selected = tuple(sorted(order[i].probe_id for i in best_set))
    evaluation = objective.evaluate(selected)
    meta = {
        "method": "branch-and-bound 0/1 knapsack",
        "constraint": "sum(cost*x) <= B (no all-target constraint)",
        "bb_value": best_value / scale if mode == "coverage" else best_value,
        "nodes_bound": "fractional knapsack",
    }
    return Solution(
        solver="ilp-branch-and-bound",
        objective=mode,
        evaluation=evaluation,
        meta=meta,
    )
