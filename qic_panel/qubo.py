"""Exact QUBO encoding of the official objective.

Because ``Cov_t in {0,1}`` on this dataset (each target has exactly one covering
probe), the coverage terms are linear in ``x`` and the *only* non-linearity is
the one-sided budget penalty ``P_B * max(0, cost - B)**2``.  We encode that
penalty exactly with binary slack variables whose weights are powers of two.

For a budget ``B`` let ``K = floor(log2(B)) + 1`` and
``S = sum_k 2**k y_k`` with ``y_k in {0,1}``.  Then

    E(x, y) = xi*T + sum_p a_p x_p + P_B * (cost(x) + S - B)**2

satisfies, for every ``x``::

    min_y E(x, y) = Q(x).

* If ``cost(x) <= B``, choose ``S = B - cost(x)`` (representable because
  ``S`` ranges over ``0..2**K - 1 >= B``), giving zero budget penalty.
* If ``cost(x) > B``, the minimum over ``S >= 0`` is attained at ``S = 0`` and
  equals ``P_B * (cost(x) - B)**2``.

The expansion of the squared penalty gives the usual QUBO matrix
``E = offset + sum_i Q_ii z_i + sum_{i<j} Q_ij z_i z_j`` with
``Q_ii = P_B c_i^2 - 2 P_B B c_i`` (plus ``a_p`` for probe variables),
``Q_ij = 2 P_B c_i c_j``, and ``offset = P_B B^2 + xi T``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

from .config import OfficialConfig
from .objective import OfficialObjective


@dataclass
class SlackQUBO:
    """A QUBO in the form ``offset + sum_i Q_ii z_i + sum_{i<j} Q_ij z_i z_j``."""

    variables: Tuple[str, ...]
    offset: float
    diag: Dict[str, float]
    offdiag: Dict[Tuple[str, str], float]
    meta: Dict[str, object] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.variables)

    def _pair(self, a: str, b: str) -> Tuple[str, str]:
        return (a, b) if a <= b else (b, a)

    def energy(self, assignment: Mapping[str, bool]) -> float:
        value = self.offset
        for name, coeff in self.diag.items():
            if assignment.get(name, False):
                value += coeff
        for (a, b), coeff in self.offdiag.items():
            if assignment.get(a, False) and assignment.get(b, False):
                value += coeff
        return value

    def energy_bits(self, bits: Sequence[int]) -> float:
        if len(bits) != self.size:
            raise ValueError(f"expected {self.size} bits, got {len(bits)}")
        assignment = {name: bool(bit) for name, bit in zip(self.variables, bits)}
        return self.energy(assignment)

    def energy_of(self, selected: Iterable[str], slack_bits: Sequence[int]) -> float:
        """Energy for a probe selection plus explicit slack bits."""
        selected_set = set(selected)
        assignment = {name: name in selected_set for name in self.variables}
        slack_names = self.meta.get("slack_variables", ())
        if len(slack_bits) != len(slack_names):
            raise ValueError("wrong number of slack bits")
        for name, bit in zip(slack_names, slack_bits):
            assignment[name] = bool(bit)
        return self.energy(assignment)

    def min_over_slack(self, selected: Iterable[str]) -> float:
        """Analytical minimum over slack bits; equals ``Q(x)``."""
        selected = tuple(selected)
        probes = self.meta["probes"]
        costs = self.meta["costs"]
        linear = self.meta["linear"]
        constant = self.meta["linear_constant"]
        budget = self.meta["budget"]
        p_b = self.meta["P_B"]
        cost = sum(costs[p] for p in selected)
        return (
            constant
            + sum(linear[p] for p in selected)
            + p_b * max(0.0, cost - budget) ** 2
        )

    def brute_force_slack_min(self, selected: Iterable[str]) -> Tuple[float, Tuple[int, ...]]:
        """Brute-force the slack minimum (used only in tests / validation)."""
        slack_names = self.meta.get("slack_variables", ())
        best_energy = math.inf
        best_bits: Tuple[int, ...] = ()
        for mask in range(1 << len(slack_names)):
            bits = tuple((mask >> k) & 1 for k in range(len(slack_names)))
            energy = self.energy_of(selected, bits)
            if energy < best_energy - 1e-12:
                best_energy = energy
                best_bits = bits
        return best_energy, best_bits

    def terms(self) -> List[Tuple[str, str, float]]:
        """Long-format matrix terms (diagonal and upper triangle)."""
        rows: List[Tuple[str, str, float]] = []
        for name in self.variables:
            coeff = self.diag.get(name, 0.0)
            if coeff:
                rows.append((name, name, coeff))
        for (a, b), coeff in self.offdiag.items():
            if coeff:
                rows.append((a, b, coeff))
        return rows


def slack_weights(budget: float) -> List[int]:
    """Power-of-two slack weights covering ``0..budget``."""
    if budget < 0:
        raise ValueError("budget must be non-negative")
    if abs(budget - round(budget)) > 1e-9:
        raise ValueError("slack encoding requires an integer budget")
    budget = int(round(budget))
    if budget == 0:
        return []
    n_bits = int(math.floor(math.log2(budget))) + 1
    return [1 << k for k in range(n_bits)]


def build_slack_qubo(
    objective: OfficialObjective,
    probes: Sequence[str] | None = None,
    include_all_probes: bool = False,
    budget: float | None = None,
) -> SlackQUBO:
    """Build the exact slack QUBO.

    By default only covering probes are included: a probe that covers no target
    has ``a_p = quality >= 0`` and positive cost, so it can never improve a
    minimum.  Pass ``include_all_probes=True`` to keep every candidate probe.
    """
    cfg = objective.config
    budget = cfg.budget if budget is None else float(budget)
    if probes is None:
        if include_all_probes:
            probes = [p.probe_id for p in objective.dataset.probes]
        else:
            probes = list(objective.dataset.covering_probe_ids())
    probes = tuple(probes)

    weights = slack_weights(budget)
    slack_names = tuple(f"s{k}" for k in range(len(weights)))
    variables = probes + slack_names

    p_b = cfg.P_B
    costs = {pid: objective.dataset.probe_by_id[pid].cost for pid in probes}
    linear = {pid: objective.coefficient(pid).linear for pid in probes}
    linear_constant = objective.linear_constant()

    offset = p_b * budget ** 2 + linear_constant
    diag: Dict[str, float] = {}
    offdiag: Dict[Tuple[str, str], float] = {}

    for pid in probes:
        c = costs[pid]
        diag[pid] = p_b * c * c - 2.0 * p_b * budget * c + linear[pid]
    for k, w in enumerate(weights):
        name = slack_names[k]
        diag[name] = p_b * w * w - 2.0 * p_b * budget * w

    probe_list = list(probes)
    for i, a in enumerate(probe_list):
        for b in probe_list[i + 1 :]:
            coeff = 2.0 * p_b * costs[a] * costs[b]
            if coeff:
                offdiag[(a, b)] = coeff
    for i, wa in enumerate(weights):
        for j in range(i + 1, len(weights)):
            coeff = 2.0 * p_b * wa * weights[j]
            if coeff:
                offdiag[(slack_names[i], slack_names[j])] = coeff
    for pid in probe_list:
        for k, w in enumerate(weights):
            coeff = 2.0 * p_b * costs[pid] * w
            if coeff:
                offdiag[(pid, slack_names[k])] = coeff

    meta = {
        "budget": budget,
        "P_B": p_b,
        "probes": probes,
        "slack_variables": slack_names,
        "slack_weights": tuple(weights),
        "costs": costs,
        "linear": linear,
        "linear_constant": linear_constant,
        "n_probe_variables": len(probes),
        "n_slack_variables": len(weights),
    }
    return SlackQUBO(
        variables=variables,
        offset=offset,
        diag=diag,
        offdiag=offdiag,
        meta=meta,
    )


def verify_qubo(
    objective: OfficialObjective,
    qubo: SlackQUBO,
    trials: int = 50,
    seed: int = 0,
    check_slack_bruteforce: bool = True,
) -> Dict[str, float]:
    """Cross-check the QUBO against the evaluator on random selections."""
    rng = random.Random(seed)
    probes = list(qubo.meta["probes"])
    max_direct = 0.0
    max_slack = 0.0
    for _ in range(trials):
        selected = [p for p in probes if rng.random() < 0.5]
        direct = objective.q(selected)
        via_slack = qubo.min_over_slack(selected)
        max_direct = max(max_direct, abs(direct - via_slack))
        if check_slack_bruteforce:
            brute, _ = qubo.brute_force_slack_min(selected)
            max_slack = max(max_slack, abs(brute - via_slack))
    return {
        "max_abs_error_direct_vs_slack": max_direct,
        "max_abs_error_slack_vs_bruteforce": max_slack,
        "trials": float(trials),
    }
