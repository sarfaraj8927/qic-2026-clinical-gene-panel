"""Exact and heuristic solver tests against the proven optimum."""

from __future__ import annotations

import unittest
from pathlib import Path

from qic_panel.config import OfficialConfig
from qic_panel.data import load_dataset
from qic_panel.objective import OfficialObjective
from qic_panel.solvers.annealing import solve_sa
from qic_panel.solvers.exact import min_q_by_weight, pareto_frontier, solve_exact
from qic_panel.solvers.greedy import solve_greedy
from qic_panel.solvers.ilp import solve_ilp

ROOT = Path(__file__).resolve().parents[1]

EXACT_Q = 2861.921248483036
COVERAGE_Q = 3120.054284


class SolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = load_dataset(ROOT)
        cls.config = OfficialConfig.from_json(ROOT / "configs" / "official.json")
        cls.objective = OfficialObjective(cls.dataset, cls.config)
        cls.exact_qubo = solve_exact(cls.objective, mode="qubo")
        cls.exact_cov = solve_exact(cls.objective, mode="coverage")

    def test_exact_qubo_optimum(self) -> None:
        solution = self.exact_qubo
        self.assertAlmostEqual(solution.q, EXACT_Q, places=6)
        self.assertTrue(solution.feasible)
        self.assertEqual(solution.cost, 100)
        self.assertEqual(len(solution.selected), 48)
        self.assertEqual(solution.evaluation.kpis["num_targets_covered"], 63)
        self.assertAlmostEqual(solution.evaluation.kpis["covered_weight"], 181)

    def test_exact_coverage_optimum(self) -> None:
        solution = self.exact_cov
        self.assertTrue(solution.feasible)
        self.assertEqual(solution.cost, 100)
        self.assertAlmostEqual(solution.evaluation.kpis["covered_weight"], 196)
        self.assertEqual(solution.evaluation.kpis["num_targets_covered"], 62)
        self.assertAlmostEqual(solution.q, COVERAGE_Q, places=3)
        self.assertEqual(len(solution.selected), 48)

    def test_ilp_matches_exact_qubo(self) -> None:
        ilp = solve_ilp(self.objective, mode="qubo")
        self.assertTrue(ilp.feasible)
        self.assertAlmostEqual(ilp.q, self.exact_qubo.q, places=6)
        self.assertEqual(ilp.cost, 100)

    def test_ilp_matches_exact_coverage(self) -> None:
        ilp = solve_ilp(self.objective, mode="coverage")
        self.assertTrue(ilp.feasible)
        self.assertAlmostEqual(
            ilp.evaluation.kpis["covered_weight"],
            self.exact_cov.evaluation.kpis["covered_weight"],
            places=9,
        )
        self.assertAlmostEqual(ilp.q, self.exact_cov.q, places=6)

    def test_greedy_is_feasible_and_not_better_than_exact(self) -> None:
        for mode in ("qubo", "coverage"):
            greedy = solve_greedy(self.objective, mode=mode)
            self.assertTrue(greedy.feasible)
            self.assertGreaterEqual(greedy.q, self.exact_qubo.q - 1e-6)
            self.assertLessEqual(greedy.cost, self.config.budget)

    def test_sa_is_feasible_and_close(self) -> None:
        sa = solve_sa(self.objective, seeds=(0, 1, 2), steps=6000)
        self.assertTrue(sa.feasible)
        self.assertLessEqual(sa.cost, self.config.budget)
        self.assertGreaterEqual(sa.q, self.exact_qubo.q - 1e-6)
        self.assertLess(sa.q - self.exact_qubo.q, 200.0)

    def test_no_solver_exceeds_budget(self) -> None:
        for solution in (self.exact_qubo, self.exact_cov):
            self.assertLessEqual(solution.cost, self.config.budget)

    def test_min_q_by_weight(self) -> None:
        table = min_q_by_weight(self.objective)
        self.assertAlmostEqual(table[181]["Q"], EXACT_Q, places=6)
        self.assertAlmostEqual(table[196]["Q"], COVERAGE_Q, places=3)
        self.assertLessEqual(table[181]["cost"], 100)
        self.assertLessEqual(table[196]["cost"], 100)

    def test_pareto_frontier(self) -> None:
        frontier = pareto_frontier(self.objective)
        weights = [int(row["weight"]) for row in frontier]
        qs = [float(row["Q"]) for row in frontier]
        self.assertEqual(weights, sorted(weights))
        self.assertEqual(len(weights), len(set(weights)))
        # non-dominated lower envelope: Q strictly increases with coverage
        for left, right in zip(qs, qs[1:]):
            self.assertLess(left, right)
        self.assertIn(181, weights)
        self.assertIn(196, weights)
        for row in frontier:
            self.assertLessEqual(float(row["cost"]), self.config.budget)


if __name__ == "__main__":
    unittest.main()
