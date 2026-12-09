"""Tests for the general multi-coverer formulation, kernel and AI layer."""

from __future__ import annotations

import itertools
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qic_panel.ai import (  # noqa: E402
    GradientBoostRanker,
    LinearRanker,
    binary_importance_labels,
    build_training_set,
    coverage_aware_selection,
    probe_feature_matrix,
    soft_importance_labels,
)
from qic_panel.config import OfficialConfig  # noqa: E402
from qic_panel.data import Dataset, Probe, Target  # noqa: E402
from qic_panel.general import (  # noqa: E402
    GeneratorSpec,
    build_general_qubo,
    generate_instance,
    general_qubo_energy,
    greedy_general,
    solve_general_exact,
    solve_general_sa,
)
from qic_panel.general.kernel import exact_kernel  # noqa: E402
from qic_panel.objective import OfficialObjective  # noqa: E402


def _tiny_instance(seed: int = 7):
    return generate_instance(
        GeneratorSpec(
            n_targets=2,
            n_probes=6,
            coverers_min=2,
            coverers_max=3,
            budget_fraction=0.5,
            seed=seed,
            n_chromosomes=2,
        )
    )


class TestGeneralQUBO(unittest.TestCase):
    def test_qubo_is_exact_for_every_selection(self) -> None:
        inst = _tiny_instance()
        objective = inst.objective
        qubo = build_general_qubo(objective)
        probes = list(qubo.probe_ids)
        target_ids = list(qubo.target_ids)
        ranges = [range(len(qubo.coverers[tid]) + 1) for tid in target_ids]
        n_slack = len(qubo.qubo.meta["slack_variables"])
        for r in range(len(probes) + 1):
            for selected in itertools.combinations(probes, r):
                direct = objective.q(selected)
                best = math.inf
                for choice in itertools.product(*ranges):
                    z = dict(zip(target_ids, choice))
                    for bits in itertools.product([0, 1], repeat=n_slack):
                        best = min(best, general_qubo_energy(qubo, selected, z, bits))
                self.assertAlmostEqual(direct, best, places=6)

    def test_qubo_ground_state_matches_exact_optimum(self) -> None:
        # This instance exposed a missing z-z consistency term during
        # development, so it is kept as a regression test.
        inst = generate_instance(
            GeneratorSpec(
                n_targets=2,
                n_probes=5,
                coverers_min=2,
                coverers_max=3,
                budget_fraction=0.5,
                seed=1,
                n_chromosomes=2,
            )
        )
        qubo = build_general_qubo(inst.objective)
        exact = solve_general_exact(inst.objective, max_probes=20)
        self.assertLessEqual(qubo.size, 14)
        best = min(
            qubo.qubo.energy_bits(tuple((mask >> k) & 1 for k in range(qubo.size)))
            for mask in range(1 << qubo.size)
        )
        self.assertAlmostEqual(best, exact.q, places=6)

    def test_qubo_metadata_matches_instance(self) -> None:
        inst = _tiny_instance()
        qubo = build_general_qubo(inst.objective)
        self.assertEqual(qubo.qubo.meta["n_probe_variables"], len(qubo.probe_ids))
        self.assertGreater(qubo.penalty, 0.0)
        self.assertGreater(qubo.size, len(qubo.probe_ids))


class TestGeneralHeuristics(unittest.TestCase):
    def test_sa_and_greedy_are_valid_panels(self) -> None:
        inst = generate_instance(
            GeneratorSpec(n_targets=10, n_probes=18, coverers_min=2, coverers_max=3, seed=0)
        )
        obj = inst.objective
        exact = solve_general_exact(obj)
        greedy = greedy_general(obj)
        sa = solve_general_sa(obj, seeds=(0, 1, 2), steps=8000)
        for panel in (greedy, sa.selected):
            self.assertLessEqual(obj.q(panel), obj.q(()))
            self.assertLessEqual(
                obj.kpis(panel)["total_cost"], obj.config.budget + 1e-9
            )
        # The exact value is a lower bound; the heuristic must not beat it and
        # should at least improve the greedy start.
        self.assertGreaterEqual(sa.q, exact.q - 1e-9)
        self.assertLessEqual(sa.q, obj.q(greedy) + 1e-9)


class TestExactKernel(unittest.TestCase):
    def _dataset(self) -> Dataset:
        targets = [Target("T0", "chr1", 0, 100, 3), Target("T1", "chr1", 200, 300, 5)]
        probes = [
            Probe("P_good", "chr1", 0, 50, 50, 0.50, 62.0, 0.01, 1),
            Probe("P_bad", "chr1", 0, 50, 50, 0.55, 63.0, 0.02, 3),
            Probe("P_decoy", "chr1", 500, 550, 50, 0.45, 61.0, 0.00, 1),
            Probe("P_other", "chr1", 200, 250, 50, 0.52, 62.5, 0.01, 1),
        ]
        edges = [
            ("P_good", "T0"),
            ("P_bad", "T0"),
            ("P_other", "T1"),
        ]
        return Dataset(targets, probes, edges)

    def test_kernel_removes_dominated_and_decoy_probes(self) -> None:
        dataset = self._dataset()
        objective = OfficialObjective(dataset, OfficialConfig(budget=10.0))
        kernel = exact_kernel(objective)
        self.assertIn("P_decoy", kernel.removed)
        self.assertIn("P_bad", kernel.removed)
        self.assertIn("P_good", kernel.kept)
        self.assertIn("P_other", kernel.kept)

    def test_kernel_preserves_optimum(self) -> None:
        inst = generate_instance(
            GeneratorSpec(n_targets=10, n_probes=22, coverers_min=2, coverers_max=3, seed=3)
        )
        obj = inst.objective
        full = solve_general_exact(obj)
        kernel = exact_kernel(obj)
        reduced = solve_general_exact(obj, probes=kernel.kept)
        self.assertAlmostEqual(full.q, reduced.q, places=9)


class TestAIRanker(unittest.TestCase):
    def _objectives(self, seeds):
        return [
            generate_instance(
                GeneratorSpec(
                    n_targets=8,
                    n_probes=20,
                    coverers_min=2,
                    coverers_max=3,
                    budget_fraction=0.4,
                    seed=seed,
                    n_chromosomes=4,
                )
            ).objective
            for seed in seeds
        ]

    def test_training_and_prediction(self) -> None:
        train = build_training_set(self._objectives(range(4)), temperature=5.0, max_probes=20)
        self.assertEqual(train.X.shape[1], len(train.feature_names))
        linear = LinearRanker().fit(train.X, train.y)
        boosted = GradientBoostRanker(n_estimators=20, max_thresholds=8).fit(train.X, train.y)
        for model in (linear, boosted):
            predictions = model.predict(train.X)
            self.assertEqual(predictions.shape, (len(train),))
            self.assertTrue(np.all(np.isfinite(predictions)))

    def test_binary_labels_are_membership_frequencies(self) -> None:
        inst = generate_instance(
            GeneratorSpec(n_targets=4, n_probes=10, coverers_min=2, coverers_max=3, seed=3)
        )
        ids, binary = binary_importance_labels(inst.objective, max_probes=20)
        _, soft = soft_importance_labels(inst.objective, max_probes=20)
        self.assertEqual(len(ids), len(binary))
        self.assertTrue(np.all(binary >= 0.0))
        self.assertTrue(np.all(binary <= 1.0))
        self.assertGreater(float(binary.max()), 0.0)
        # Both labels describe the same probes, so their supports overlap.
        self.assertTrue(np.any((binary > 0) & (soft > 0)))

    def test_coverage_aware_selection(self) -> None:
        inst = generate_instance(
            GeneratorSpec(n_targets=8, n_probes=20, coverers_min=2, coverers_max=3, seed=5)
        )
        ids, X = probe_feature_matrix(inst.objective)
        model = LinearRanker().fit(X, np.linspace(0, 1, len(ids)))
        scores = model.predict(X)
        for k in (4, 6, 8):
            chosen = coverage_aware_selection(inst.objective, ids, scores, k)
            self.assertEqual(len(chosen), k)
            self.assertTrue(set(chosen).issubset(set(ids)))
            covered = set()
            for pid in chosen:
                covered.update(inst.dataset.coverage_matrix().get(pid, ()))
            self.assertGreater(len(covered), 0)


if __name__ == "__main__":
    unittest.main()
