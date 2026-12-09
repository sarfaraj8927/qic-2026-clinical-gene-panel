"""Shared solver result type."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

from ..objective import Evaluation


@dataclass
class Solution:
    solver: str
    objective: str
    evaluation: Evaluation
    meta: Dict[str, object] = field(default_factory=dict)

    @property
    def selected(self) -> Tuple[str, ...]:
        return self.evaluation.selected

    @property
    def q(self) -> float:
        return self.evaluation.q

    @property
    def cost(self) -> float:
        return self.evaluation.cost

    @property
    def feasible(self) -> bool:
        return self.evaluation.feasible

    def to_dict(self) -> Dict[str, object]:
        payload = {
            "solver": self.solver,
            "objective": self.objective,
            "Q": self.q,
            "cost": self.cost,
            "feasible": self.feasible,
            "num_probes": len(self.selected),
            "weighted_coverage_pct": self.evaluation.kpis["weighted_coverage_pct"],
            "selected_probes": list(self.selected),
        }
        payload.update(self.evaluation.to_dict())
        payload.update(self.meta)
        return payload
