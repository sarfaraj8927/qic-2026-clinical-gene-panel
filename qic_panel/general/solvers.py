"""Heuristics for general multi-coverer panel instances.

The single-coverer instance is a knapsack and is solved exactly by
:mod:`qic_panel.solvers.exact`.  Multi-coverer instances are not: coverage is
submodular and the shaping term penalises over-coverage, so we need genuine
search.  These routines maintain cost, probe quality and per-target coverage
incrementally, which makes each toggle O(degree) instead of O(instance).
"""

from __future__ import annotations

import math
import random
from typing import Dict, Iterable, List, Sequence, Tuple

from ..objective import OfficialObjective
from ..solvers.base import Solution


def _initial_state(
    objective: OfficialObjective,
    selected: Iterable[str],
) -> Tuple[Dict[str, int], float, float]:
    dataset = objective.dataset
    selected_set = set(selected)
    cov = {t.target_id: 0 for t in dataset.targets}
    cost = 0.0
    quality = 0.0
    for pid in selected_set:
        cost += dataset.probe_by_id[pid].cost
        quality += objective.coefficient(pid).quality
        for tid in dataset.coverage_matrix().get(pid, ()):
            cov[tid] += 1
    return cov, cost, quality


def _q_from_state(objective: OfficialObjective, cov: Dict[str, int], cost: float, quality: float) -> float:
    cfg = objective.config
    budget = cfg.P_B * max(0.0, cost - cfg.budget) ** 2
    reward = -cfg.alpha * sum(
        t.clinical_weight for t in objective.dataset.targets if cov[t.target_id] >= 1
    )
    shaping = cfg.xi * sum((c - 1.0) ** 2 for c in cov.values())
    return quality + budget + reward + shaping


def _toggle_delta(
    objective: OfficialObjective,
    pid: str,
    cov: Dict[str, int],
    cost: float,
    adding: bool,
) -> float:
    cfg = objective.config
    dataset = objective.dataset
    delta_cov = 1 if adding else -1
    delta_cost = dataset.probe_by_id[pid].cost * delta_cov
    delta_quality = objective.coefficient(pid).quality * delta_cov
    new_cost = cost + delta_cost
    old_budget = cfg.P_B * max(0.0, cost - cfg.budget) ** 2
    new_budget = cfg.P_B * max(0.0, new_cost - cfg.budget) ** 2
    delta = delta_quality + new_budget - old_budget
    for tid in dataset.coverage_matrix().get(pid, ()):
        c = cov[tid]
        nc = c + delta_cov
        target = dataset.target_by_id[tid]
        was = 1.0 if c >= 1 else 0.0
        now = 1.0 if nc >= 1 else 0.0
        delta -= cfg.alpha * target.clinical_weight * (now - was)
        delta += cfg.xi * ((nc - 1.0) ** 2 - (c - 1.0) ** 2)
    return delta


def greedy_general(
    objective: OfficialObjective,
    probes: Sequence[str] | None = None,
    max_steps: int | None = None,
) -> Tuple[str, ...]:
    """Deterministic greedy: add the probe with the best Q improvement per cost."""
    dataset = objective.dataset
    probes = list(probes if probes is not None else dataset.covering_probe_ids())
    cov, cost, quality = _initial_state(objective, ())
    selected: List[str] = []
    remaining = set(probes)
    steps = 0
    while remaining and (max_steps is None or steps < max_steps):
        best = None
        for pid in remaining:
            delta = _toggle_delta(objective, pid, cov, cost, adding=True)
            if delta >= -1e-12:
                continue
            c = dataset.probe_by_id[pid].cost
            score = (-delta) / max(c, 1e-9)
            key = (score, -delta, -c, pid)
            if best is None or key > best[0]:
                best = (key, pid, delta)
        if best is None:
            break
        _, pid, delta = best
        remaining.remove(pid)
        selected.append(pid)
        for tid in dataset.coverage_matrix().get(pid, ()):
            cov[tid] += 1
        cost += dataset.probe_by_id[pid].cost
        quality += objective.coefficient(pid).quality
        steps += 1
    return tuple(selected)


def _run_chain(
    objective: OfficialObjective,
    probe_ids: Sequence[str],
    rng: random.Random,
    steps: int,
    t0: float,
    t1: float,
    initial: Sequence[str],
) -> Tuple[float, Tuple[str, ...]]:
    dataset = objective.dataset
    cov, cost, quality = _initial_state(objective, initial)
    current = set(initial)
    current_q = _q_from_state(objective, cov, cost, quality)
    best_q = current_q
    best = tuple(sorted(current))
    n = len(probe_ids)
    for step in range(steps):
        frac = step / max(1, steps - 1)
        temperature = t0 * (t1 / t0) ** frac
        pid = probe_ids[rng.randrange(n)]
        adding = pid not in current
        delta = _toggle_delta(objective, pid, cov, cost, adding)
        if delta <= 0 or rng.random() < math.exp(-delta / max(temperature, 1e-12)):
            sign = 1 if adding else -1
            if adding:
                current.add(pid)
            else:
                current.remove(pid)
            cost += sign * dataset.probe_by_id[pid].cost
            quality += sign * objective.coefficient(pid).quality
            for tid in dataset.coverage_matrix().get(pid, ()):
                cov[tid] += sign
            current_q += delta
            if current_q < best_q - 1e-12:
                best_q = current_q
                best = tuple(sorted(current))
    return best_q, best


def local_search_general(
    objective: OfficialObjective,
    initial: Sequence[str],
    probes: Sequence[str] | None = None,
    max_rounds: int = 100,
    max_probe_pool: int = 400,
) -> Tuple[str, ...]:
    """Best-improvement add / remove / swap local search.

    The neighbourhood is evaluated with the exact objective.  It is intended
    for small and medium instances; ``max_probe_pool`` guards larger ones.
    """
    dataset = objective.dataset
    pool = list(probes if probes is not None else dataset.covering_probe_ids())
    if len(pool) > max_probe_pool:
        pool = pool[:max_probe_pool]
    current = set(initial)
    current_q = objective.q(current)
    for _ in range(max_rounds):
        best_q = current_q
        best_move = None
        outside = [p for p in pool if p not in current]
        inside = list(current)
        for pid in outside:
            cand = current | {pid}
            q = objective.q(cand)
            if q < best_q - 1e-9:
                best_q, best_move = q, ("add", pid, None)
        for pid in inside:
            cand = current - {pid}
            q = objective.q(cand)
            if q < best_q - 1e-9:
                best_q, best_move = q, ("remove", pid, None)
        if not inside or not outside:
            pass
        else:
            for add in outside:
                for rem in inside:
                    cand = (current - {rem}) | {add}
                    q = objective.q(cand)
                    if q < best_q - 1e-9:
                        best_q, best_move = q, ("swap", add, rem)
        if best_move is None:
            break
        kind, a, b = best_move
        if kind == "add":
            current.add(a)
        elif kind == "remove":
            current.discard(a)
        else:
            current.discard(b)
            current.add(a)
        current_q = best_q
    return tuple(sorted(current))


def solve_general_sa(
    objective: OfficialObjective,
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    steps: int = 20000,
    t0: float = 50.0,
    t1: float = 0.01,
    probes: Sequence[str] | None = None,
    initial: Sequence[str] | None = None,
) -> Solution:
    dataset = objective.dataset
    probe_ids = sorted(probes if probes is not None else dataset.covering_probe_ids())
    start = tuple(initial) if initial is not None else greedy_general(objective, probe_ids)
    best_q = math.inf
    best: Tuple[str, ...] = start
    histories: List[Dict[str, object]] = []
    for seed in seeds:
        rng = random.Random(seed)
        q, panel = _run_chain(objective, probe_ids, rng, steps, t0, t1, start)
        histories.append({"seed": seed, "best_Q": q, "n_probes": len(panel)})
        if q < best_q - 1e-12:
            best_q = q
            best = panel
    if len(probe_ids) <= 250:
        polished = local_search_general(objective, best, probe_ids, max_probe_pool=250)
        polished_q = objective.q(polished)
        if polished_q < best_q - 1e-12:
            best_q = polished_q
            best = polished
    return Solution(
        solver="general-simulated-annealing",
        objective="qubo",
        evaluation=objective.evaluate(best),
        meta={
            "method": "Metropolis on the official Q plus add/remove/swap polish",
            "seeds": list(seeds),
            "steps_per_seed": steps,
            "initial": "greedy" if initial is None else "supplied",
            "histories": histories,
        },
    )
