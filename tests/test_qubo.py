"""Exact slack-QUBO tests."""

from __future__ import annotations

import random
import unittest
from pathlib import Path

from qic_panel.config import OfficialConfig
from qic_panel.data import load_dataset
from qic_panel.objective import OfficialObjective
from qic_panel.qubo import (
    build_slack_qubo,
    slack_weights,
    verify_qubo,
)

ROOT = Path(__file__).resolve().parents[1]


class QuboTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = load_dataset(ROOT)
        cls.config = OfficialConfig.from_json(ROOT / "configs" / "official.json")
        cls.objective = OfficialObjective(cls.dataset, cls.config)
        cls.qubo = build_slack_qubo(cls.objective)

    def test_slack_weights(self) -> None:
        self.assertEqual(slack_weights(100), [1, 2, 4, 8, 16, 32, 64])
        self.assertEqual(slack_weights(0), [])
        self.assertGreaterEqual(sum(slack_weights(100)), 100)

    def test_size(self) -> None:
        self.assertEqual(self.qubo.meta["n_probe_variables"], 65)
        self.assertEqual(self.qubo.meta["n_slack_variables"], 7)
        self.assertEqual(self.qubo.size, 72)

    def test_min_over_slack_matches_objective(self) -> None:
        rng = random.Random(3)
        probes = list(self.qubo.meta["probes"])
        for _ in range(100):
            selected = [p for p in probes if rng.random() < 0.5]
            self.assertAlmostEqual(
                self.qubo.min_over_slack(selected),
                self.objective.q(selected),
                places=6,
            )

    def test_bruteforce_slack_matches_analytical(self) -> None:
        rng = random.Random(11)
        probes = list(self.qubo.meta["probes"])
        for _ in range(10):
            selected = [p for p in probes if rng.random() < 0.5]
            brute, _ = self.qubo.brute_force_slack_min(selected)
            self.assertAlmostEqual(
                brute, self.qubo.min_over_slack(selected), places=6
            )

    def test_verify_qubo(self) -> None:
        result = verify_qubo(self.objective, self.qubo, trials=25, seed=0)
        self.assertLess(result["max_abs_error_direct_vs_slack"], 1e-6)
        self.assertLess(result["max_abs_error_slack_vs_bruteforce"], 1e-6)

    def test_empty_panel_ground_state(self) -> None:
        self.assertAlmostEqual(self.qubo.min_over_slack([]), 8000.0, places=6)
        brute, bits = self.qubo.brute_force_slack_min([])
        self.assertAlmostEqual(brute, 8000.0, places=6)
        self.assertEqual(sum(b * w for b, w in zip(bits, self.qubo.meta["slack_weights"])), 100)

    def test_offset_and_terms(self) -> None:
        self.assertAlmostEqual(
            self.qubo.offset,
            self.config.P_B * self.config.budget ** 2
            + self.config.xi * len(self.dataset.targets),
            places=6,
        )
        rows = self.qubo.terms()
        self.assertGreater(len(rows), self.qubo.size)

    def test_sub_qubo(self) -> None:
        probes = ["P20012", "P20017", "P20018"]
        qubo = build_slack_qubo(self.objective, probes=probes, budget=8)
        self.assertEqual(qubo.meta["n_probe_variables"], 3)
        self.assertEqual(qubo.meta["n_slack_variables"], 4)
        for mask in range(8):
            selected = [probes[i] for i in range(3) if mask & (1 << i)]
            if sum(self.dataset.probe_by_id[p].cost for p in selected) <= 8:
                self.assertAlmostEqual(
                    qubo.min_over_slack(selected), self.objective.q(selected), places=6
                )


if __name__ == "__main__":
    unittest.main()
