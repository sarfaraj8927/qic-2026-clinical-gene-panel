"""Hybrid decomposition, Lagrangian and QAOA simulator tests."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

from qic_panel.config import OfficialConfig
from qic_panel.data import load_dataset
from qic_panel.hybrid.chromosome import (
    chromosome_summary,
    partition_by_chromosome,
    verify_same_chromosome,
)
from qic_panel.hybrid.lagrangian import build_tables, solve_lagrangian
from qic_panel.hybrid.qaoa import qaoa_solve
from qic_panel.objective import OfficialObjective
from qic_panel.qubo import build_slack_qubo
from qic_panel.solvers.exact import solve_exact

ROOT = Path(__file__).resolve().parents[1]


class HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = load_dataset(ROOT)
        cls.config = OfficialConfig.from_json(ROOT / "configs" / "official.json")
        cls.objective = OfficialObjective(cls.dataset, cls.config)
        cls.exact = solve_exact(cls.objective, mode="qubo")

    def test_partition(self) -> None:
        partition = partition_by_chromosome(self.dataset)
        self.assertEqual(len(partition), 21)
        self.assertEqual(sum(len(v) for v in partition.values()), 65)
        self.assertTrue(verify_same_chromosome(self.dataset))

    def test_chromosome_summary(self) -> None:
        rows = chromosome_summary(self.dataset, self.objective)
        self.assertEqual(sum(r["n_probes"] for r in rows), 65)
        self.assertEqual(sum(r["n_targets"] for r in rows), 80)
        self.assertEqual(sum(r["total_cost"] for r in rows), 155)
        self.assertEqual(sum(r["total_weight"] for r in rows), 224)

    def test_tables_monotone(self) -> None:
        tables = build_tables(self.objective)
        for table in tables:
            benefits = [entry[0] for entry in table.at_most]
            self.assertEqual(benefits, sorted(benefits))
            self.assertEqual(benefits[0], 0.0)
            cost, value, subset = table.choose(0.0)
            self.assertGreaterEqual(cost, 0)
            self.assertEqual(len(subset), len(set(subset)))

    def test_lagrangian_binding_budget(self) -> None:
        solution = solve_lagrangian(self.objective)
        self.assertTrue(solution.feasible)
        self.assertGreater(solution.meta["lambda"], 0.0)
        self.assertTrue(solution.meta["lambda_positive"])
        self.assertLessEqual(solution.cost, self.config.budget)
        self.assertGreaterEqual(solution.q, self.exact.q - 1e-6)
        # The decomposition is a heuristic; the gap is reported honestly.
        self.assertLess(solution.q - self.exact.q, 500.0)
        self.assertGreaterEqual(
            solution.meta["dual_benefit_upper_bound"],
            -self.exact.q + self.objective.linear_constant() - 1e-6,
        )

    def test_qaoa_finds_small_block_optimum(self) -> None:
        partition = partition_by_chromosome(self.dataset)
        # chr14 has two covering probes: small enough for a statevector QAOA
        chrom = "chr14"
        probes = partition[chrom]
        budget = sum(self.dataset.probe_by_id[p].cost for p in probes)
        qubo = build_slack_qubo(self.objective, probes=probes, budget=budget)
        self.assertLessEqual(qubo.size, 8)
        result = qaoa_solve(qubo, p=1, samples=3000, seed=0, max_qubits=8)
        self.assertEqual(result.n_qubits, qubo.size)
        self.assertTrue(result.found_optimum)
        self.assertAlmostEqual(result.sampled_best_energy, result.exact_energy, places=9)
        self.assertGreater(result.probability_of_exact, 0.0)

    def test_qaoa_rejects_large_qubo(self) -> None:
        qubo = build_slack_qubo(self.objective)  # 72 variables
        with self.assertRaises(ValueError):
            qaoa_solve(qubo, max_qubits=10)


if __name__ == "__main__":
    unittest.main()
