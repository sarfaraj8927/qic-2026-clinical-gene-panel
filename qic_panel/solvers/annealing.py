"""Simulated annealing on the official QUBO objective.

The state is a subset of the 65 covering probes.  The energy is the exact
official ``Q(x)`` (including the one-sided budget penalty), so the sampler
explores infeasible panels and is pushed back by the penalty.  Cost and the
linear part of ``Q`` are maintained incrementally, so each move is O(1).

Multiple deterministic seeds are run and the best panel is returned.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple

from ..objective import OfficialObjective
from .base import Solution
from .exact import build_items


def _run_chain(
    objective: OfficialObjective,
    probe_ids: Sequence[str],
    costs: Dict[str, int],
    linear: Dict[str, float],
    constant: float,
    p_b: float,
    budget: float,
    rng: random.Random,
    steps: int,
    t0: float,
    t1: float,
    initial: Sequence[str] | None = None,
) -> Tuple[float, Tuple[str, ...]]:
    current = set(initial or ())
    current_cost = sum(costs[p] for p in current)
    current_linear = sum(linear[p] for p in current)

    def energy(cost: int, lin: float) -> float:
        return constant + lin + p_b * max(0.0, cost - budget) ** 2

    current_q = energy(current_cost, current_linear)
    best_q = current_q
    best = tuple(sorted(current))
    n = len(probe_ids)
    for step in range(steps):
        frac = step / max(1, steps - 1)
        temperature = t0 * (t1 / t0) ** frac
        probe = probe_ids[rng.randrange(n)]
        if probe in current:
            current.remove(probe)
            new_cost = current_cost - costs[probe]
            new_linear = current_linear - linear[probe]
        else:
            current.add(probe)
            new_cost = current_cost + costs[probe]
            new_linear = current_linear + linear[probe]
        new_q = energy(new_cost, new_linear)
        delta = new_q - current_q
        if delta <= 0 or rng.random() < math.exp(-delta / max(temperature, 1e-12)):
            current_cost = new_cost
            current_linear = new_linear
            current_q = new_q
            if current_q < best_q - 1e-12:
                best_q = current_q
                best = tuple(sorted(current))
        else:
            # revert the toggle
            if probe in current:
                current.remove(probe)
            else:
                current.add(probe)
    return best_q, best


def solve_sa(
    objective: OfficialObjective,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    steps: int = 20000,
    t0: float = 500.0,
    t1: float = 0.05,
    initial: Sequence[str] | None = None,
) -> Solution:
    items = build_items(objective)
    probe_ids = [item.probe_id for item in items]
    costs = {item.probe_id: item.cost for item in items}
    linear = {item.probe_id: -item.benefit for item in items}
    constant = objective.linear_constant()

    best_q = math.inf
    best: Tuple[str, ...] = ()
    histories: List[Dict[str, object]] = []
    for seed in seeds:
        rng = random.Random(seed)
        q, panel = _run_chain(
            objective,
            probe_ids,
            costs,
            linear,
            constant,
            objective.config.P_B,
            objective.config.budget,
            rng,
            steps,
            t0,
            t1,
            initial=initial,
        )
        histories.append({"seed": seed, "best_Q": q, "n_probes": len(panel)})
        if q < best_q - 1e-12:
            best_q = q
            best = panel
    return Solution(
        solver="simulated-annealing",
        objective="qubo",
        evaluation=objective.evaluate(best),
        meta={
            "method": "single-flip Metropolis on the official Q",
            "seeds": list(seeds),
            "steps_per_seed": steps,
            "histories": histories,
        },
    )
