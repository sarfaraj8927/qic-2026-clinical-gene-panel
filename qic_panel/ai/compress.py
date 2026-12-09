"""Turning learned probe scores into a small, cover-aware candidate set.

A pure top-``k`` list can contain several interchangeable probes for the same
target and leave another target uncovered.  The selector below therefore mixes
the learned importance score with the weighted coverage it adds.  The result is
the candidate set handed to the QUBO/quantum stage; on small instances its
optimal value can be compared exactly with the full-instance optimum.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from ..objective import OfficialObjective


def normalise_scores(probe_ids: Sequence[str], scores: np.ndarray) -> Dict[str, float]:
    scores = np.asarray(scores, dtype=np.float64)
    lo, hi = float(scores.min()), float(scores.max())
    if hi - lo < 1e-12:
        return {pid: 0.5 for pid in probe_ids}
    return {pid: float((s - lo) / (hi - lo)) for pid, s in zip(probe_ids, scores)}


def coverage_aware_selection(
    objective: OfficialObjective,
    probe_ids: Sequence[str],
    scores: np.ndarray,
    k: int,
    coverage_weight: float = 1.0,
) -> Tuple[str, ...]:
    """Greedy selection balancing learned importance and new target coverage."""
    dataset = objective.dataset
    score = normalise_scores(probe_ids, scores)
    remaining = set(probe_ids)
    selected: List[str] = []
    covered: set[str] = set()
    total_weight = max(1.0, dataset.total_weight)
    while remaining and len(selected) < k:
        best = None
        for pid in remaining:
            targets = dataset.coverage_matrix().get(pid, ())
            gain = sum(
                dataset.target_by_id[tid].clinical_weight
                for tid in targets
                if tid not in covered
            )
            value = coverage_weight * (gain / total_weight) + score[pid]
            key = (value, gain, score[pid], pid)
            if best is None or key > best[0]:
                best = (key, pid)
        _, pid = best
        selected.append(pid)
        remaining.remove(pid)
        covered.update(dataset.coverage_matrix().get(pid, ()))

    # Repair: if a target is still uncovered and a redundant selected probe can
    # be swapped out, do it.
    for target in dataset.targets:
        if target.target_id in covered:
            continue
        candidates = [
            pid
            for pid in remaining
            if target.target_id in dataset.coverage_matrix().get(pid, ())
        ]
        if not candidates:
            continue
        candidate = max(candidates, key=lambda pid: (score[pid], pid))
        # Find a selected probe that can be removed without uncovering a target.
        removable = []
        for pid in selected:
            counts: Dict[str, int] = {}
            for other in selected:
                if other == pid:
                    continue
                for tid in dataset.coverage_matrix().get(other, ()):
                    counts[tid] = counts.get(tid, 0) + 1
            if all(counts.get(tid, 0) >= 1 for tid in covered):
                removable.append(pid)
        if removable:
            victim = min(removable, key=lambda pid: (score[pid], pid))
            selected.remove(victim)
            selected.append(candidate)
            remaining.discard(candidate)
            remaining.add(victim)
            covered = set()
            for pid in selected:
                covered.update(dataset.coverage_matrix().get(pid, ()))
    return tuple(sorted(selected))
