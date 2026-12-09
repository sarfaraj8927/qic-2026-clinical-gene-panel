"""Greedy baseline with a small local-search improvement pass.

All candidate panels in the greedy/local-search loop satisfy ``cost <= B``, so
the official objective is exactly linear there:
``Q = xi*T + sum_p a_p x_p``.  Maintaining the running sum makes every move an
O(1) evaluation instead of a full re-evaluation.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from ..objective import OfficialObjective
from .base import Solution
from .exact import Item, build_items


def _greedy_order(items: Sequence[Item], mode: str) -> List[Item]:
    if mode == "qubo":
        key = lambda item: (item.benefit / item.cost if item.cost else item.benefit)
    elif mode == "coverage":
        key = lambda item: (item.weight / item.cost if item.cost else item.weight)
    else:
        raise ValueError("mode must be 'qubo' or 'coverage'")
    return sorted(items, key=lambda item: (-key(item), item.probe_id))


def solve_greedy(
    objective: OfficialObjective,
    mode: str = "qubo",
    local_search: bool = True,
) -> Solution:
    """Greedy by value/cost, then add/swap local search on the true objective."""
    budget = objective.config.budget
    items = build_items(objective)
    by_id = {item.probe_id: item for item in items}
    # linear coefficient a_p = -benefit_p
    linear: Dict[str, float] = {item.probe_id: -item.benefit for item in items}
    constant = objective.linear_constant()

    selected: List[str] = []
    cost = 0
    q = constant
    for item in _greedy_order(items, mode):
        if cost + item.cost <= budget:
            selected.append(item.probe_id)
            cost += item.cost
            q += linear[item.probe_id]

    if local_search:
        changed = True
        while changed:
            changed = False
            chosen = set(selected)
            # add pass
            for item in items:
                if item.probe_id in chosen or cost + item.cost > budget:
                    continue
                if q + linear[item.probe_id] < q - 1e-9:
                    selected.append(item.probe_id)
                    cost += item.cost
                    q += linear[item.probe_id]
                    changed = True
                    break
            if changed:
                continue
            # 1-for-1 swap pass
            for out_id in list(selected):
                base_cost = cost - by_id[out_id].cost
                base_q = q - linear[out_id]
                for in_item in items:
                    if in_item.probe_id in chosen:
                        continue
                    if base_cost + in_item.cost > budget:
                        continue
                    if base_q + linear[in_item.probe_id] < q - 1e-9:
                        selected.remove(out_id)
                        selected.append(in_item.probe_id)
                        cost = base_cost + in_item.cost
                        q = base_q + linear[in_item.probe_id]
                        changed = True
                        break
                if changed:
                    break

    selected = tuple(sorted(selected))
    return Solution(
        solver="greedy" + ("+local" if local_search else ""),
        objective=mode,
        evaluation=objective.evaluate(selected),
        meta={
            "method": "greedy value/cost",
            "local_search": local_search,
            "linear_objective_used_for_moves": True,
        },
    )
