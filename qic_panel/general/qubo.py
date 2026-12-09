"""QUBO encoding for general multi-coverer panel instances.

When a target can be covered by several probes, ``Cov_t`` is an integer in
``0..k_t`` and the official objective contains genuinely non-linear coverage
terms ``min(1, Cov_t)`` and ``(Cov_t - 1)**2``.  We linearise them with a
one-hot variable ``z[t, c]`` meaning "target ``t`` is covered exactly ``c``
times" (``c = 0..k_t``):

    sum_c z[t, c]                    = 1
    sum_c c * z[t, c]                = sum_{p covers t} x_p
    min(1, Cov_t)                    = sum_{c >= 1} z[t, c]
    (Cov_t - 1)**2                   = sum_c (c - 1)**2 z[t, c]

Both equalities are enforced with a quadratic penalty ``P``.  The budget
penalty is encoded exactly with power-of-two slack bits, exactly as in the
single-coverer module.  With ``P`` larger than the range of the remaining
terms, for every probe selection ``x``

    min_{z, slack} E(x, z, slack) = Q(x),

so the QUBO is an exact reformulation, not a relaxation.  The penalty is
chosen automatically from a conservative bound on that range and can also be
passed explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Sequence, Tuple

from ..objective import OfficialObjective
from ..qubo import SlackQUBO, slack_weights


def _add_diag(diag: Dict[str, float], name: str, value: float) -> None:
    if value:
        diag[name] = diag.get(name, 0.0) + value


def _add_off(offdiag: Dict[Tuple[str, str], float], a: str, b: str, value: float) -> None:
    if not value or a == b:
        return
    pair = (a, b) if a <= b else (b, a)
    offdiag[pair] = offdiag.get(pair, 0.0) + value


def default_coverage_penalty(objective: OfficialObjective) -> float:
    """Conservative penalty that makes the one-hot encoding exact.

    The penalty must dominate every possible change in the non-penalty terms,
    so we sum their worst-case magnitudes and multiply by a safety factor.
    """
    cfg = objective.config
    dataset = objective.dataset
    linear_range = sum(abs(objective.coefficient(pid).linear) for pid in dataset.covering_probe_ids())
    reward_range = cfg.alpha * sum(t.clinical_weight for t in dataset.targets)
    shaping_range = cfg.xi * sum(
        max(1, len(dataset.target_coverers()[t.target_id]) - 1) ** 2
        for t in dataset.targets
    )
    total_cost = sum(dataset.probe_by_id[pid].cost for pid in dataset.covering_probe_ids())
    budget_range = cfg.P_B * (max(cfg.budget, total_cost - cfg.budget) ** 2 + cfg.budget ** 2)
    scale = linear_range + reward_range + shaping_range + budget_range
    return max(1_000.0, 10.0 * scale)


@dataclass
class GeneralQUBO:
    """QUBO plus the decoding metadata for a multi-coverer instance."""

    qubo: SlackQUBO
    probe_ids: Tuple[str, ...]
    target_ids: Tuple[str, ...]
    coverers: Dict[str, Tuple[str, ...]]
    onehot: Dict[str, Tuple[str, ...]]
    penalty: float

    @property
    def size(self) -> int:
        return self.qubo.size

    def decode(self, assignment: Mapping[str, bool]) -> Tuple[Tuple[str, ...], Dict[str, int], Dict[str, int]]:
        """Return ``(selected_probes, coverage_counts, z_counts)``."""
        selected = tuple(pid for pid in self.probe_ids if assignment.get(pid, False))
        coverage = {tid: 0 for tid in self.target_ids}
        for pid in selected:
            for tid in self.coverers:
                if pid in self.coverers[tid]:
                    coverage[tid] += 1
        z_counts: Dict[str, int] = {}
        for tid in self.target_ids:
            counts = [c for c, name in enumerate(self.onehot[tid]) if assignment.get(name, False)]
            z_counts[tid] = counts[0] if len(counts) == 1 else -1
        return selected, coverage, z_counts

    def auxiliary_assignment(self, selected: Sequence[str]) -> Dict[str, bool]:
        """Canonical auxiliary bits for a probe selection (for validation)."""
        selected_set = set(selected)
        coverage = {tid: sum(1 for pid in self.coverers[tid] if pid in selected_set) for tid in self.target_ids}
        assignment: Dict[str, bool] = {pid: pid in selected_set for pid in self.probe_ids}
        for tid in self.target_ids:
            for c, name in enumerate(self.onehot[tid]):
                assignment[name] = coverage[tid] == c
        for k, name in enumerate(self.qubo.meta["slack_variables"]):
            assignment[name] = False
        # Greedily pick the slack value that minimises the budget term.
        budget = self.qubo.meta["budget"]
        cost = sum(self.qubo.meta["costs"][pid] for pid in selected_set)
        remaining = max(0.0, budget - cost)
        for weight, name in zip(self.qubo.meta["slack_weights"], self.qubo.meta["slack_variables"]):
            if weight <= remaining:
                assignment[name] = True
                remaining -= weight
        return assignment


def build_general_qubo(
    objective: OfficialObjective,
    probes: Sequence[str] | None = None,
    include_all_probes: bool = False,
    budget: float | None = None,
    penalty: float | None = None,
) -> GeneralQUBO:
    """Build an exact QUBO for a general (possibly multi-coverer) instance."""
    cfg = objective.config
    dataset = objective.dataset
    budget = cfg.budget if budget is None else float(budget)
    if probes is None:
        if include_all_probes:
            probes = [p.probe_id for p in dataset.probes]
        else:
            probes = list(dataset.covering_probe_ids())
    probes = tuple(probes)

    target_ids = tuple(t.target_id for t in dataset.targets)
    probe_set = set(probes)
    coverers = {
        tid: tuple(pid for pid in dataset.target_coverers()[tid] if pid in probe_set)
        for tid in target_ids
    }

    if penalty is None:
        penalty = default_coverage_penalty(objective)

    weights = slack_weights(budget)
    slack_names = tuple(f"s{k}" for k in range(len(weights)))
    onehot = {
        tid: tuple(f"z:{tid}:{c}" for c in range(len(coverers[tid]) + 1))
        for tid in target_ids
    }
    aux_names = tuple(name for tid in target_ids for name in onehot[tid])
    variables = probes + aux_names + slack_names

    p_b = cfg.P_B
    costs = {pid: dataset.probe_by_id[pid].cost for pid in probes}
    # Only the probe-quality part is linear in ``x`` here.  Coverage reward and
    # shaping are expressed through the one-hot variables below; using the
    # single-coverer ``coefficient.linear`` would double count them.
    linear = {pid: objective.coefficient(pid).quality for pid in probes}

    diag: Dict[str, float] = {}
    offdiag: Dict[Tuple[str, str], float] = {}
    offset = p_b * budget ** 2

    # Probe quality terms (off-target, GC, Tm).
    for pid in probes:
        _add_diag(diag, pid, linear[pid])

    # Budget penalty, exactly as in the single-coverer module.
    for pid in probes:
        c = costs[pid]
        _add_diag(diag, pid, p_b * c * c - 2.0 * p_b * budget * c)
    for k, w in enumerate(weights):
        _add_diag(diag, slack_names[k], p_b * w * w - 2.0 * p_b * budget * w)
    probe_list = list(probes)
    for i, a in enumerate(probe_list):
        for b in probe_list[i + 1 :]:
            _add_off(offdiag, a, b, 2.0 * p_b * costs[a] * costs[b])
    for i, wa in enumerate(weights):
        for j in range(i + 1, len(weights)):
            _add_off(offdiag, slack_names[i], slack_names[j], 2.0 * p_b * wa * weights[j])
    for pid in probe_list:
        for k, w in enumerate(weights):
            _add_off(offdiag, pid, slack_names[k], 2.0 * p_b * costs[pid] * w)

    # Per-target one-hot encoding of the coverage count.
    for tid in target_ids:
        names = onehot[tid]
        k = len(coverers[tid])
        # P * (sum_c z_c - 1)^2
        for name in names:
            _add_diag(diag, name, -penalty)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                _add_off(offdiag, a, b, 2.0 * penalty)
        offset += penalty

        # P * (sum_c c z_c - sum_p x_p)^2
        for c, name in enumerate(names):
            _add_diag(diag, name, penalty * c * c)
        target_probes = coverers[tid]
        for pid in target_probes:
            _add_diag(diag, pid, penalty)
        for i, a in enumerate(target_probes):
            for b in target_probes[i + 1 :]:
                _add_off(offdiag, a, b, 2.0 * penalty)
        for c, name in enumerate(names):
            for c2 in range(c + 1, len(names)):
                _add_off(
                    offdiag, name, names[c2], 2.0 * penalty * c * c2
                )
        for c, name in enumerate(names):
            if c == 0:
                continue
            for pid in target_probes:
                _add_off(offdiag, name, pid, -2.0 * penalty * c)

        # Reward -alpha * w_t * min(1, Cov_t) and shaping xi*(Cov_t-1)^2.
        target = dataset.target_by_id[tid]
        for c, name in enumerate(names):
            _add_diag(diag, name, cfg.xi * (c - 1) ** 2 - (cfg.alpha * target.clinical_weight if c >= 1 else 0.0))

    meta = {
        "budget": budget,
        "P_B": p_b,
        "P_cov": penalty,
        "probes": probes,
        "slack_variables": slack_names,
        "slack_weights": tuple(weights),
        "costs": costs,
        "linear": linear,
        "n_probe_variables": len(probes),
        "n_aux_variables": len(aux_names),
        "n_slack_variables": len(weights),
        "target_ids": target_ids,
        "coverers": coverers,
        "onehot": onehot,
        "mode": "general",
    }
    qubo = SlackQUBO(
        variables=variables,
        offset=offset,
        diag=diag,
        offdiag=offdiag,
        meta=meta,
    )
    return GeneralQUBO(
        qubo=qubo,
        probe_ids=probes,
        target_ids=target_ids,
        coverers=coverers,
        onehot=onehot,
        penalty=penalty,
    )


def general_qubo_energy(
    general: GeneralQUBO,
    selected: Sequence[str],
    z_choices: Mapping[str, int] | None = None,
    slack_bits: Sequence[int] | None = None,
) -> float:
    """Energy for explicit probe/z/slack choices (used in tests and validation)."""
    selected_set = set(selected)
    assignment: Dict[str, bool] = {pid: pid in selected_set for pid in general.probe_ids}
    if z_choices is None:
        z_choices = {
            tid: sum(1 for pid in general.coverers[tid] if pid in selected_set)
            for tid in general.target_ids
        }
    for tid, choice in z_choices.items():
        for c, name in enumerate(general.onehot[tid]):
            assignment[name] = c == choice
    slack_names = general.qubo.meta["slack_variables"]
    if slack_bits is None:
        slack_bits = [0] * len(slack_names)
    for name, bit in zip(slack_names, slack_bits):
        assignment[name] = bool(bit)
    return general.qubo.energy(assignment)
