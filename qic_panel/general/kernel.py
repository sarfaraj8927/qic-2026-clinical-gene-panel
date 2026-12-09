"""Structure-preserving exact kernelisation.

Some probes are provably irrelevant.  Two safe rules are used here:

1. A probe that covers no target can never improve the objective: it adds
   non-negative probe quality and positive cost while changing no coverage
   term.  Removing it is exact.
2. Probes that cover exactly the same target set are interchangeable as far as
   coverage is concerned.  If probe ``q`` has ``cost_q <= cost_p`` and
   ``quality_q <= quality_p`` (with at least one strict inequality), then any
   panel containing ``p`` can replace it by ``q`` (or drop ``p`` if ``q`` is
   already selected) without increasing ``Q``.  Removing ``p`` is exact.

Both rules are certificates, not heuristics: the optimal value is unchanged.
They shrink the candidate set before the learned ranker or the quantum sampler
sees it, which is exactly the kind of instance reduction that matters at panel
scale.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Sequence, Tuple

from ..objective import OfficialObjective


@dataclass
class KernelResult:
    kept: Tuple[str, ...]
    removed: Tuple[str, ...]
    reasons: Dict[str, str] = field(default_factory=dict)
    groups: Dict[FrozenSet[str], Tuple[str, ...]] = field(default_factory=dict)

    @property
    def n_removed(self) -> int:
        return len(self.removed)

    @property
    def compression_ratio(self) -> float:
        total = len(self.kept) + len(self.removed)
        return len(self.kept) / total if total else 1.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "kept": list(self.kept),
            "removed": list(self.removed),
            "n_kept": len(self.kept),
            "n_removed": self.n_removed,
            "compression_ratio": self.compression_ratio,
            "reasons": dict(self.reasons),
        }


def exact_kernel(objective: OfficialObjective, probes: Sequence[str] | None = None) -> KernelResult:
    """Apply the two exact reduction rules and return the residual probe set."""
    dataset = objective.dataset
    probe_ids = list(
        probes
        if probes is not None
        else [probe.probe_id for probe in dataset.probes]
    )
    coverage = dataset.coverage_matrix()
    kept: List[str] = []
    removed: List[str] = []
    reasons: Dict[str, str] = {}

    groups: Dict[FrozenSet[str], List[str]] = {}
    for pid in probe_ids:
        targets = frozenset(coverage.get(pid, ()))
        if not targets:
            removed.append(pid)
            reasons[pid] = "covers no target (exact: never beneficial)"
            continue
        groups.setdefault(targets, []).append(pid)

    for targets, members in groups.items():
        if len(members) == 1:
            kept.append(members[0])
            continue
        # Keep the Pareto frontier of (cost, quality); both are minimised.
        members = sorted(
            members,
            key=lambda pid: (
                dataset.probe_by_id[pid].cost,
                objective.coefficient(pid).quality,
                pid,
            ),
        )
        survivors: List[str] = []
        for pid in members:
            cost = dataset.probe_by_id[pid].cost
            quality = objective.coefficient(pid).quality
            dominated = False
            for other in survivors:
                oc = dataset.probe_by_id[other].cost
                oq = objective.coefficient(other).quality
                if oc <= cost and oq <= quality and (oc < cost or oq < quality):
                    dominated = True
                    reasons[pid] = f"dominated by {other} on identical coverage set"
                    break
            if dominated:
                removed.append(pid)
            else:
                survivors.append(pid)
        kept.extend(survivors)

    kept.sort()
    removed.sort()
    return KernelResult(
        kept=tuple(kept),
        removed=tuple(removed),
        reasons=reasons,
        groups={targets: tuple(sorted(members)) for targets, members in groups.items()},
    )
