"""Pure-Python statevector QAOA for small sub-QUBOs.

No Qiskit dependency: the simulator is a straightforward statevector
implementation for at most ``max_qubits`` qubits (default 12, i.e. 4096
amplitudes).  It is used on small chromosome blocks, where the exact optimum is
also known, so the QAOA result can be compared honestly.

The QUBO energies are shifted and rescaled to ``[0, 1]`` before optimisation;
this is a constant shift plus a positive rescaling, so the ground state is
unchanged and the optimiser is not swamped by the ``P_B`` budget scale.
"""

from __future__ import annotations

import cmath
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from ..qubo import SlackQUBO


@dataclass
class QAOAResult:
    n_qubits: int
    p: int
    params: Tuple[float, ...]
    expected_energy: float
    exact_energy: float
    exact_bits: Tuple[int, ...]
    most_probable_bits: Tuple[int, ...]
    most_probable_energy: float
    sampled_best_bits: Tuple[int, ...]
    sampled_best_energy: float
    probability_of_exact: float
    found_optimum: bool
    energy_shift: float
    energy_scale: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_qubits": self.n_qubits,
            "p": self.p,
            "params": list(self.params),
            "expected_energy": self.expected_energy,
            "exact_energy": self.exact_energy,
            "exact_bits": list(self.exact_bits),
            "most_probable_bits": list(self.most_probable_bits),
            "most_probable_energy": self.most_probable_energy,
            "sampled_best_bits": list(self.sampled_best_bits),
            "sampled_best_energy": self.sampled_best_energy,
            "probability_of_exact": self.probability_of_exact,
            "found_optimum": self.found_optimum,
            "energy_shift": self.energy_shift,
            "energy_scale": self.energy_scale,
        }


def _all_energies(qubo: SlackQUBO) -> List[float]:
    return [qubo.energy_bits(_bits(mask, qubo.size)) for mask in range(1 << qubo.size)]


def _bits(mask: int, n: int) -> Tuple[int, ...]:
    return tuple((mask >> k) & 1 for k in range(n))


def _uniform_state(n_qubits: int) -> List[complex]:
    amplitude = 1.0 / math.sqrt(1 << n_qubits)
    return [complex(amplitude, 0.0)] * (1 << n_qubits)


def _apply_cost(state: List[complex], energies: Sequence[float], gamma: float) -> None:
    for index, energy in enumerate(energies):
        state[index] *= cmath.exp(-1j * gamma * energy)


def _apply_mixer(state: List[complex], beta: float, n_qubits: int) -> None:
    cos_b = math.cos(beta)
    sin_b = math.sin(beta)
    for qubit in range(n_qubits):
        step = 1 << qubit
        block = step << 1
        for base in range(0, len(state), block):
            for offset in range(step):
                i = base + offset
                j = i + step
                a = state[i]
                b = state[j]
                state[i] = cos_b * a - 1j * sin_b * b
                state[j] = cos_b * b - 1j * sin_b * a


def _expected_energy(state: Sequence[complex], energies: Sequence[float]) -> float:
    return sum(abs(amplitude) ** 2 * energy for amplitude, energy in zip(state, energies))


def _run_circuit(
    energies: Sequence[float],
    n_qubits: int,
    params: Sequence[float],
    p: int,
) -> List[complex]:
    state = _uniform_state(n_qubits)
    for layer in range(p):
        beta = params[layer]
        gamma = params[p + layer]
        _apply_cost(state, energies, gamma)
        _apply_mixer(state, beta, n_qubits)
    return state


def _optimise(
    energies: Sequence[float],
    n_qubits: int,
    p: int,
    restarts: int,
    rng: random.Random,
) -> Tuple[float, Tuple[float, ...]]:
    best_value = math.inf
    best_params: Tuple[float, ...] = tuple(0.0 for _ in range(2 * p))

    def evaluate(params: Sequence[float]) -> float:
        state = _run_circuit(energies, n_qubits, params, p)
        return _expected_energy(state, energies)

    # Deterministic grid for p=1.
    if p == 1:
        grid = 28
        for i in range(grid):
            beta = math.pi * (i + 0.5) / grid
            for j in range(grid):
                gamma = math.pi * (j + 0.5) / grid
                value = evaluate((beta, gamma))
                if value < best_value:
                    best_value = value
                    best_params = (beta, gamma)
    else:
        for _ in range(restarts):
            params = [rng.uniform(0.0, 2.0 * math.pi) for _ in range(2 * p)]
            value = evaluate(params)
            # coordinate descent with shrinking steps
            for step in (0.8, 0.4, 0.2, 0.1, 0.05, 0.02):
                improved = True
                while improved:
                    improved = False
                    for k in range(2 * p):
                        for delta in (-step, step):
                            trial = list(params)
                            trial[k] += delta
                            trial_value = evaluate(trial)
                            if trial_value < value - 1e-12:
                                params, value = trial, trial_value
                                improved = True
            if value < best_value:
                best_value = value
                best_params = tuple(params)

    # Final local polish for both p=1 and p>=2.
    params = list(best_params)
    value = best_value
    for step in (0.05, 0.02, 0.01, 0.005, 0.002):
        improved = True
        while improved:
            improved = False
            for k in range(2 * p):
                for delta in (-step, step):
                    trial = list(params)
                    trial[k] += delta
                    trial_value = evaluate(trial)
                    if trial_value < value - 1e-12:
                        params, value = trial, trial_value
                        improved = True
    return value, tuple(params)


def qaoa_solve(
    qubo: SlackQUBO,
    p: int = 1,
    restarts: int = 8,
    samples: int = 2000,
    seed: int = 0,
    max_qubits: int = 12,
) -> QAOAResult:
    """Run statevector QAOA on ``qubo`` and report the exact comparison."""
    if qubo.size > max_qubits:
        raise ValueError(
            f"QUBO has {qubo.size} variables; raise max_qubits or use a smaller block"
        )
    n = qubo.size
    raw = _all_energies(qubo)
    shift = min(raw)
    scale = max(raw) - shift
    if scale <= 0:
        scale = 1.0
    energies = [(value - shift) / scale for value in raw]

    rng = random.Random(seed)
    expected_norm, params = _optimise(energies, n, p, restarts, rng)
    state = _run_circuit(energies, n, params, p)
    probabilities = [abs(amplitude) ** 2 for amplitude in state]

    exact_index = min(range(len(raw)), key=lambda idx: raw[idx])
    most_probable_index = max(range(len(probabilities)), key=lambda idx: probabilities[idx])

    # Sample from the final distribution.
    cumulative: List[float] = []
    running = 0.0
    for prob in probabilities:
        running += prob
        cumulative.append(running)
    sampled_best_index = exact_index
    sampled_best_energy = raw[exact_index]
    for _ in range(samples):
        draw = rng.random()
        # bisect
        lo, hi = 0, len(cumulative) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if cumulative[mid] < draw:
                lo = mid + 1
            else:
                hi = mid
        index = lo
        if raw[index] < sampled_best_energy - 1e-12:
            sampled_best_energy = raw[index]
            sampled_best_index = index

    exact_energy = raw[exact_index]
    return QAOAResult(
        n_qubits=n,
        p=p,
        params=params,
        expected_energy=shift + scale * expected_norm,
        exact_energy=exact_energy,
        exact_bits=_bits(exact_index, n),
        most_probable_bits=_bits(most_probable_index, n),
        most_probable_energy=raw[most_probable_index],
        sampled_best_bits=_bits(sampled_best_index, n),
        sampled_best_energy=sampled_best_energy,
        probability_of_exact=probabilities[exact_index],
        found_optimum=sampled_best_energy <= exact_energy + 1e-9,
        energy_shift=shift,
        energy_scale=scale,
    )
