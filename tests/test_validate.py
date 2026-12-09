"""Submission validator tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from qic_panel.config import OfficialConfig
from qic_panel.data import load_dataset
from qic_panel.objective import OfficialObjective
from qic_panel.solvers.exact import solve_exact
from qic_panel.validate import read_panel, validate_panel, validate_panel_file

ROOT = Path(__file__).resolve().parents[1]


class ValidatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = load_dataset(ROOT)
        cls.config = OfficialConfig.from_json(ROOT / "configs" / "official.json")
        cls.objective = OfficialObjective(cls.dataset, cls.config)
        cls.panel = solve_exact(cls.objective, mode="qubo").selected

    def test_valid_panel_passes(self) -> None:
        report = validate_panel(self.panel, self.dataset, self.config)
        self.assertTrue(report.passed, report.errors)
        self.assertAlmostEqual(report.metrics["Q"], self.objective.q(self.panel), places=6)
        self.assertLessEqual(report.metrics["total_cost"], self.config.budget)

    def test_empty_panel_fails(self) -> None:
        report = validate_panel([], self.dataset, self.config)
        self.assertFalse(report.passed)
        self.assertTrue(any("empty" in e for e in report.errors))

    def test_unknown_probe_fails(self) -> None:
        report = validate_panel(list(self.panel) + ["NOPE"], self.dataset, self.config)
        self.assertFalse(report.passed)
        self.assertTrue(any("unknown" in e for e in report.errors))

    def test_duplicate_probe_fails(self) -> None:
        report = validate_panel(list(self.panel) + [self.panel[0]], self.dataset, self.config)
        self.assertFalse(report.passed)
        self.assertTrue(any("duplicate" in e for e in report.errors))

    def test_over_budget_fails(self) -> None:
        all_covering = list(self.dataset.covering_probe_ids())
        report = validate_panel(all_covering, self.dataset, self.config)
        self.assertFalse(report.passed)
        self.assertTrue(any("over budget" in e for e in report.errors))

    def test_expected_mismatch_fails(self) -> None:
        report = validate_panel(
            self.panel, self.dataset, self.config, expected={"Q": 0.0}
        )
        self.assertFalse(report.passed)
        self.assertTrue(any("does not match" in e for e in report.errors))

    def test_csv_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "panel.csv"
            path.write_text(
                "probe_id\n" + "\n".join(self.panel) + "\n", encoding="utf-8"
            )
            self.assertEqual(read_panel(path), list(self.panel))
            report = validate_panel_file(path, self.dataset, self.config)
            self.assertTrue(report.passed, report.errors)


if __name__ == "__main__":
    unittest.main()
