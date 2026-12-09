"""Objective semantics, template reproduction and KPI tests."""

from __future__ import annotations

import random
import unittest
from pathlib import Path

from qic_panel.config import OfficialConfig
from qic_panel.data import load_dataset
from qic_panel.objective import OfficialObjective

ROOT = Path(__file__).resolve().parents[1]

TEMPLATE_PANEL = (
    "P20005 P20007 P20008 P20012 P20022 P20037 P20045 P20055 P20059 P20071 "
    "P20073 P20076 P20083 P20089 P20090 P20096 P20106 P20110 P20116 P20118 "
    "P20122 P20125 P20134 P20137 P20152 P20155 P20159 P20166 P20170 P20173 "
    "P20178 P20179 P20180 P20181 P20194 P20199 P20200 P20204 P20210 P20222 "
    "P20227 P20233 P20235 P20237 P20238 P20252"
).split()

QOPT_PANEL = (
    "P20012 P20017 P20018 P20028 P20029 P20041 P20047 P20048 P20058 P20059 "
    "P20063 P20067 P20070 P20071 P20078 P20087 P20088 P20093 P20094 P20116 "
    "P20117 P20118 P20123 P20131 P20133 P20134 P20137 P20142 P20150 P20168 "
    "P20170 P20188 P20195 P20200 P20204 P20205 P20208 P20210 P20211 P20215 "
    "P20243 P20244 P20246 P20251 P20253 P20255 P20257 P20258"
).split()

COVOPT_PANEL = (
    "P20012 P20017 P20018 P20028 P20029 P20041 P20047 P20058 P20059 P20063 "
    "P20067 P20070 P20071 P20078 P20086 P20087 P20088 P20093 P20094 P20098 "
    "P20109 P20116 P20117 P20118 P20123 P20133 P20137 P20142 P20168 P20170 "
    "P20185 P20188 P20189 P20196 P20200 P20204 P20205 P20210 P20215 P20239 "
    "P20243 P20244 P20246 P20251 P20253 P20255 P20257 P20258"
).split()


class ObjectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = load_dataset(ROOT)
        cls.config = OfficialConfig.from_json(ROOT / "configs" / "official.json")
        cls.objective = OfficialObjective(cls.dataset, cls.config)

    def test_template_benchmark_exact(self) -> None:
        evaluation = self.objective.evaluate(TEMPLATE_PANEL)
        self.assertAlmostEqual(evaluation.q, 7529.5887, places=3)
        self.assertAlmostEqual(evaluation.terms["budget"], 0.0, places=9)
        self.assertAlmostEqual(evaluation.terms["off_target"], 574.9023, places=3)
        self.assertAlmostEqual(evaluation.terms["gc"], 458.2620, places=3)
        self.assertAlmostEqual(evaluation.terms["tm"], 451.4243, places=3)
        self.assertAlmostEqual(evaluation.terms["coverage_reward"], -55.0, places=9)
        self.assertAlmostEqual(evaluation.terms["coverage_shaping"], 6100.0, places=9)
        self.assertEqual(evaluation.kpis["total_cost"], 99)
        self.assertAlmostEqual(
            evaluation.kpis["weighted_coverage_pct"], 24.553571428571427, places=9
        )
        self.assertEqual(len(evaluation.selected), 46)
        self.assertEqual(evaluation.kpis["num_targets_covered"], 19)

    def test_empty_panel(self) -> None:
        evaluation = self.objective.evaluate([])
        self.assertAlmostEqual(evaluation.q, 8000.0, places=9)
        self.assertEqual(evaluation.kpis["total_cost"], 0)
        self.assertEqual(evaluation.kpis["weighted_coverage_pct"], 0.0)
        self.assertEqual(evaluation.kpis["num_probes"], 0)
        self.assertAlmostEqual(
            evaluation.terms["coverage_shaping"], 100.0 * 80, places=9
        )

    def test_q_optimum_panel(self) -> None:
        evaluation = self.objective.evaluate(QOPT_PANEL)
        self.assertAlmostEqual(evaluation.q, 2861.9212, places=3)
        self.assertEqual(evaluation.kpis["total_cost"], 100)
        self.assertEqual(evaluation.kpis["num_targets_covered"], 63)
        self.assertAlmostEqual(evaluation.kpis["covered_weight"], 181, places=9)
        self.assertEqual(len(evaluation.selected), 48)
        self.assertAlmostEqual(
            evaluation.kpis["weighted_coverage_pct"], 100.0 * 181 / 224, places=9
        )

    def test_known_max_coverage_panel(self) -> None:
        # A known W=196 panel (not necessarily the min-Q one among max-W panels;
        # the exact solver finds Q=3120.0543 for that).
        evaluation = self.objective.evaluate(COVOPT_PANEL)
        self.assertAlmostEqual(evaluation.q, 3197.0883, places=3)
        self.assertEqual(evaluation.kpis["total_cost"], 100)
        self.assertEqual(evaluation.kpis["num_targets_covered"], 61)
        self.assertAlmostEqual(evaluation.kpis["covered_weight"], 196, places=9)
        self.assertEqual(len(evaluation.selected), 48)
        self.assertAlmostEqual(
            evaluation.kpis["weighted_coverage_pct"], 87.5, places=9
        )

    def test_linear_identity_on_feasible_panels(self) -> None:
        rng = random.Random(7)
        probes = list(self.dataset.covering_probe_ids())
        for _ in range(200):
            selected = [p for p in probes if rng.random() < 0.4]
            cost = sum(self.dataset.probe_by_id[p].cost for p in selected)
            if cost > self.config.budget:
                continue
            direct = self.objective.q(selected)
            linear = self.objective.linear_value(selected)
            self.assertAlmostEqual(direct, linear, places=9)

    def test_budget_penalty_is_one_sided(self) -> None:
        panel = list(self.dataset.covering_probe_ids())  # cost 155
        evaluation = self.objective.evaluate(panel)
        self.assertFalse(evaluation.feasible)
        self.assertAlmostEqual(evaluation.terms["budget"], 1000.0 * 55 ** 2, places=6)
        self.assertGreater(evaluation.q, self.objective.evaluate(QOPT_PANEL).q)

    def test_kpis(self) -> None:
        evaluation = self.objective.evaluate(QOPT_PANEL)
        kpis = evaluation.kpis
        self.assertEqual(kpis["total_weight"], 224.0)
        self.assertAlmostEqual(kpis["budget_usage_pct"], 100.0, places=9)
        self.assertEqual(kpis["num_targets"], 80)
        self.assertEqual(
            kpis["num_uncovered"], 80 - kpis["num_targets_covered"]
        )
        self.assertGreaterEqual(kpis["mean_gc_deviation"], 0.0)
        self.assertGreaterEqual(kpis["mean_tm_deviation"], 0.0)

    def test_unknown_probe_rejected(self) -> None:
        with self.assertRaises(KeyError):
            self.objective.evaluate(["NOT_A_PROBE"])

    def test_duplicate_selection_is_deduplicated(self) -> None:
        panel = ["P20012", "P20012", "P20017"]
        self.assertEqual(
            self.objective.evaluate(panel).selected, ("P20012", "P20017")
        )

    def test_config_hierarchy(self) -> None:
        self.config.validate()
        with self.assertRaises(ValueError):
            OfficialConfig(P_B=10.0).validate()


if __name__ == "__main__":
    unittest.main()
