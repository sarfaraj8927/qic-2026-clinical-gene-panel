"""Exact ground truth for general multi-coverer panel instances.

The special case in :mod:`qic_panel.solvers.exact` relies on a partition of the
targets (one covering probe per target).  Here we make no such assumption: we
enumerate all subsets of the covering probes and evaluate the official
objective directly.  This is exponential and is intended for small instances
(up to ~20 covering probes), where it provides labels for the AI layer and a
ground truth for the general heuristics and QUBO.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..objective import OfficialObjective
from ..solvers.base import Solution

CHUNK = 1 << 16


def _probe_matrix(objective: OfficialObjective, probe_ids: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dataset = objective.dataset
    target_ids = [t.target_id for t in dataset.targets]
    coverage = dataset.coverage_matrix()
    index = {pid: i for i, pid in enumerate(probe_ids)}
    A = np.zeros((len(target_ids), len(probe_ids)), dtype=np.int16)
    for tid_index, tid in enumerate(target_ids):
        for pid in dataset.target_coverers()[tid]:
            if pid in index:
                A[tid_index, index[pid]] = 1
    costs = np.array([dataset.probe_by_id[pid].cost for pid in probe_ids], dtype=np.float64)
    quality = np.array([objective.coefficient(pid).quality for pid in probe_ids], dtype=np.float64)
    weights = np.array([t.clinical_weight for t in dataset.targets], dtype=np.float64)
    return A, costs, quality, weights


def _evaluate_chunk(
    A: np.ndarray,
    costs: np.ndarray,
    quality: np.ndarray,
    weights: np.ndarray,
    masks: np.ndarray,
    config,
) -> np.ndarray:
    """Vectorised official objective for a chunk of subset masks ``(n, p)``."""
    X = masks.astype(np.int16)
    cov = X @ A.T  # (n, targets)
    cost = X @ costs  # (n,)
    qlin = X @ quality
    budget = config.P_B * np.maximum(0.0, cost - config.budget) ** 2
    reward = -config.alpha * (np.minimum(cov, 1) @ weights)
    shaping = config.xi * np.sum((cov - 1.0) ** 2, axis=1)
    return qlin + budget + reward + shaping


def enumerate_panels(
    objective: OfficialObjective,
    max_probes: int = 20,
    chunk_size: int = CHUNK,
    probes: Sequence[str] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(q_values, masks)`` for every subset of the covering probes.

    ``masks`` is a boolean array of shape ``(2**p, p)``; rows are little-endian
    bit patterns (bit ``i`` corresponds to ``probe_ids[i]``).  Pass ``probes``
    to restrict the enumeration (used for compressed candidate sets).
    """
    probe_ids = tuple(probes) if probes is not None else objective.dataset.covering_probe_ids()
    p = len(probe_ids)
    if p > max_probes:
        raise ValueError(
            f"{p} covering probes exceeds max_probes={max_probes}; use a heuristic"
        )
    A, costs, quality, weights = _probe_matrix(objective, probe_ids)
    n = 1 << p
    q_values = np.empty(n, dtype=np.float64)
    masks = np.empty((n, p), dtype=bool)
    bit = np.arange(p, dtype=np.uint32)
    for start in range(0, n, chunk_size):
        stop = min(n, start + chunk_size)
        indices = np.arange(start, stop, dtype=np.uint32)[:, None]
        bits = ((indices >> bit) & 1).astype(bool)
        masks[start:stop] = bits
        q_values[start:stop] = _evaluate_chunk(
            A, costs, quality, weights, bits, objective.config
        )
    return q_values, masks


def mask_to_panel(probe_ids: Sequence[str], mask: np.ndarray) -> Tuple[str, ...]:
    return tuple(probe_ids[i] for i, bit in enumerate(mask) if bit)


def solve_general_exact(
    objective: OfficialObjective,
    max_probes: int = 20,
    probes: Sequence[str] | None = None,
) -> Solution:
    """Exact minimiser of the official objective for a small general instance."""
    probe_ids = tuple(probes) if probes is not None else objective.dataset.covering_probe_ids()
    q_values, masks = enumerate_panels(objective, max_probes=max_probes, probes=probe_ids)
    best = int(np.argmin(q_values))
    selected = mask_to_panel(probe_ids, masks[best])
    evaluation = objective.evaluate(selected)
    return Solution(
        solver="general-bruteforce",
        objective="qubo",
        evaluation=evaluation,
        meta={
            "method": "exhaustive enumeration of covering probes",
            "n_covering_probes": len(probe_ids),
            "n_subsets": int(1 << len(probe_ids)),
            "optimality": "proven exact",
        },
    )


def near_optimal_labels(
    objective: OfficialObjective,
    epsilon: float = 0.5,
    max_probes: int = 20,
) -> Dict[str, object]:
    """Return solution-frequency labels for AI training.

    A probe's label is the fraction of panels within ``epsilon`` of the optimum
    that contain it.  This is smoother than binary optimal-panel membership and
    gives the ranker a useful notion of near-optimal importance.
    """
    probe_ids = objective.dataset.covering_probe_ids()
    q_values, masks = enumerate_panels(objective, max_probes=max_probes)
    best = float(np.min(q_values))
    near = q_values <= best + epsilon
    frequencies = masks[near].mean(axis=0) if np.any(near) else np.zeros(len(probe_ids))
    return {
        "probe_ids": probe_ids,
        "q_values": q_values,
        "masks": masks,
        "best_q": best,
        "epsilon": epsilon,
        "n_near": int(np.sum(near)),
        "frequencies": frequencies,
    }
