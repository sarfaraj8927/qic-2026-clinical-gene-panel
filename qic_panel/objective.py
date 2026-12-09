"""The exact official objective ``Q(x)`` and the graded KPIs.

Official objective (verified against the published template benchmark)::

    Q(x) = P_B * max(0, sum_p cost_p x_p - B)**2
         + rho  * sum_p (off_p / sigma_off) x_p
         + gamma* sum_p ((GC_p - mu_GC) / sigma_GC)**2 x_p
         + tau  * sum_p ((Tm_p - mu_Tm) / sigma_Tm)**2 x_p
         - alpha* sum_t w_t * min(1, Cov_t)
         + xi   * sum_t (Cov_t - 1)**2

with ``Cov_t = sum_p a_{p,t} x_p`` and ``a`` taken from ``cover.csv`` only.
Reference statistics use the sample standard deviation (``ddof=1``) over all
candidate probes.

Why ``(Cov_t - 1)**2`` and not ``max(0, Cov_t - 1)**2``?
--------------------------------------------------------
On this dataset every target has exactly one covering probe, so
``Cov_t in {0, 1}`` for every panel.  A positive-part shaping term would then be
identically zero, yet the published random panel reports ``coverage shaping =
6100 = 100 * 61`` (61 uncovered targets).  The squared form is therefore the
template's actual semantics, and it is what reproduces ``Q = 7529.6``.

Consequence: because ``Cov_t in {0,1}``, ``min(1, Cov_t) = Cov_t`` and
``(Cov_t - 1)**2 = 1 - Cov_t``.  For any feasible panel (``cost <= B``) the
objective is therefore **linear** in ``x``::

    Q(x) = xi * n_targets + sum_p a_p x_p,
    a_p = rho*off_p/sigma_off + gamma*zGC_p**2 + tau*zTm_p**2
          - alpha*W_p - xi*n_p,

where ``W_p`` is the total clinical weight covered by probe ``p`` and ``n_p`` is
the number of targets it covers.  The only non-linearity is the budget penalty,
which is encoded exactly with slack variables in :mod:`qic_panel.qubo`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from .config import OfficialConfig
from .data import Dataset


@dataclass(frozen=True)
class ProbeCoefficients:
    probe_id: str
    cost: int
    quality: float  # rho*off/sigma_off + gamma*zGC^2 + tau*zTm^2
    weight: int  # W_p: total clinical weight of covered targets
    n_targets: int  # n_p: number of covered targets
    linear: float  # a_p = quality - alpha*W_p - xi*n_p


@dataclass
class Evaluation:
    selected: Tuple[str, ...]
    terms: Dict[str, float]
    q: float
    kpis: Dict[str, float]
    coverage: Dict[str, int]
    feasible: bool
    extra: Dict[str, object] = field(default_factory=dict)

    @property
    def cost(self) -> float:
        return float(self.kpis["total_cost"])

    def to_dict(self) -> Dict[str, object]:
        return {
            "selected_probes": list(self.selected),
            "num_selected": len(self.selected),
            "terms": dict(self.terms),
            "Q": self.q,
            "kpis": dict(self.kpis),
            "feasible": self.feasible,
            **dict(self.extra),
        }


class OfficialObjective:
    """Evaluate ``Q(x)`` and the KPIs for arbitrary probe panels."""

    TERM_NAMES = (
        "budget",
        "off_target",
        "gc",
        "tm",
        "coverage_reward",
        "coverage_shaping",
    )

    def __init__(self, dataset: Dataset, config: OfficialConfig | None = None) -> None:
        self.dataset = dataset
        self.config = config or OfficialConfig()
        self.config.validate()

        self.stats = dataset.stats(ddof=self.config.std_ddof)
        self._mu_gc = self.stats.mean_gc
        self._sd_gc = self.stats.std_gc
        self._mu_tm = self.stats.mean_tm
        self._sd_tm = self.stats.std_tm
        self._sd_off = self.stats.std_off
        if self._sd_gc <= 0 or self._sd_tm <= 0 or self._sd_off <= 0:
            raise ValueError("reference standard deviations must be positive")

        self._coverage = dataset.coverage_matrix()
        self._targets = dataset.targets
        self._probes = dataset.probe_by_id
        self._total_weight = dataset.total_weight
        self._coeffs = self._build_coefficients()

    # -------------------------------------------------------------- internals
    def _build_coefficients(self) -> Dict[str, ProbeCoefficients]:
        coeffs: Dict[str, ProbeCoefficients] = {}
        for probe in self.dataset.probes:
            targets = self._coverage.get(probe.probe_id, ())
            weight = sum(self.dataset.target_by_id[t].clinical_weight for t in targets)
            n_targets = len(targets)
            quality = (
                self.config.rho * probe.off_target / self._sd_off
                + self.config.gamma * ((probe.gc - self._mu_gc) / self._sd_gc) ** 2
                + self.config.tau * ((probe.tm - self._mu_tm) / self._sd_tm) ** 2
            )
            linear = quality - self.config.alpha * weight - self.config.xi * n_targets
            coeffs[probe.probe_id] = ProbeCoefficients(
                probe_id=probe.probe_id,
                cost=probe.cost,
                quality=quality,
                weight=weight,
                n_targets=n_targets,
                linear=linear,
            )
        return coeffs

    def _normalise(self, selected: Iterable[str]) -> Tuple[str, ...]:
        if isinstance(selected, str):
            raise TypeError("selected must be an iterable of probe ids, not a string")
        unique: List[str] = []
        seen = set()
        for probe_id in selected:
            if probe_id not in self._probes:
                raise KeyError(f"unknown probe_id {probe_id!r}")
            if probe_id not in seen:
                seen.add(probe_id)
                unique.append(probe_id)
        return tuple(unique)

    # ------------------------------------------------------------------ public
    @property
    def coefficients(self) -> Dict[str, ProbeCoefficients]:
        return dict(self._coeffs)

    def coefficient(self, probe_id: str) -> ProbeCoefficients:
        return self._coeffs[probe_id]

    def coverage_vector(self, selected: Iterable[str]) -> Dict[str, int]:
        selected = self._normalise(selected)
        cov = {t.target_id: 0 for t in self._targets}
        for probe_id in selected:
            for target_id in self._coverage.get(probe_id, ()):
                cov[target_id] += 1
        return cov

    def terms(self, selected: Iterable[str]) -> Dict[str, float]:
        selected = self._normalise(selected)
        cfg = self.config
        cost = sum(self._probes[pid].cost for pid in selected)
        cov = self.coverage_vector(selected)

        budget = cfg.P_B * max(0.0, cost - cfg.budget) ** 2
        off_target = cfg.rho * sum(
            self._probes[pid].off_target / self._sd_off for pid in selected
        )
        gc = cfg.gamma * sum(
            ((self._probes[pid].gc - self._mu_gc) / self._sd_gc) ** 2
            for pid in selected
        )
        tm = cfg.tau * sum(
            ((self._probes[pid].tm - self._mu_tm) / self._sd_tm) ** 2
            for pid in selected
        )
        covered_weight = sum(
            t.clinical_weight * min(1.0, cov[t.target_id]) for t in self._targets
        )
        coverage_reward = -cfg.alpha * covered_weight
        coverage_shaping = cfg.xi * sum((value - 1.0) ** 2 for value in cov.values())

        terms = {
            "budget": budget,
            "off_target": off_target,
            "gc": gc,
            "tm": tm,
            "coverage_reward": coverage_reward,
            "coverage_shaping": coverage_shaping,
        }
        return terms

    def kpis(self, selected: Iterable[str]) -> Dict[str, float]:
        selected = self._normalise(selected)
        cost = sum(self._probes[pid].cost for pid in selected)
        cov = self.coverage_vector(selected)
        covered_weight = sum(
            t.clinical_weight for t in self._targets if cov[t.target_id] >= 1
        )
        n = len(selected)
        if n:
            mean_gc_dev = sum(
                abs(self._probes[pid].gc - self._mu_gc) for pid in selected
            ) / n
            mean_tm_dev = sum(
                abs(self._probes[pid].tm - self._mu_tm) for pid in selected
            ) / n
        else:
            mean_gc_dev = 0.0
            mean_tm_dev = 0.0
        uncovered = sorted(t.target_id for t in self._targets if cov[t.target_id] < 1)
        return {
            "weighted_coverage_pct": (
                100.0 * covered_weight / self._total_weight if self._total_weight else 0.0
            ),
            "covered_weight": float(covered_weight),
            "total_weight": float(self._total_weight),
            "total_cost": float(cost),
            "budget_usage_pct": (
                100.0 * cost / self.config.budget if self.config.budget else 0.0
            ),
            "mean_gc_deviation": mean_gc_dev,
            "mean_tm_deviation": mean_tm_dev,
            "num_probes": float(n),
            "num_targets_covered": float(
                sum(1 for t in self._targets if cov[t.target_id] >= 1)
            ),
            "num_targets": float(len(self._targets)),
            "num_uncovered": float(len(uncovered)),
        }

    def evaluate(self, selected: Iterable[str], **extra: object) -> Evaluation:
        selected = self._normalise(selected)
        terms = self.terms(selected)
        kpis = self.kpis(selected)
        q = sum(terms.values())
        return Evaluation(
            selected=selected,
            terms=terms,
            q=q,
            kpis=kpis,
            coverage=self.coverage_vector(selected),
            feasible=kpis["total_cost"] <= self.config.budget + 1e-9,
            extra=dict(extra),
        )

    def q(self, selected: Iterable[str]) -> float:
        return sum(self.terms(selected).values())

    def linear_constant(self) -> float:
        """``xi * n_targets``: the value of ``Q`` for the empty panel."""
        return self.config.xi * len(self._targets)

    def linear_value(self, selected: Iterable[str]) -> float:
        """Exact ``Q`` restricted to feasible panels (``cost <= B``)."""
        selected = self._normalise(selected)
        return self.linear_constant() + sum(
            self._coeffs[pid].linear for pid in selected
        )

    def check_linear_identity(self, selected: Iterable[str], tol: float = 1e-9) -> None:
        selected = self._normalise(selected)
        cost = sum(self._probes[pid].cost for pid in selected)
        if cost > self.config.budget + 1e-9:
            raise ValueError("linear identity only holds for feasible panels")
        direct = self.q(selected)
        linear = self.linear_value(selected)
        if abs(direct - linear) > tol:
            raise AssertionError(
                f"linear identity failed: direct={direct} linear={linear}"
            )
