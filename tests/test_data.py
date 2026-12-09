"""Dataset loading and integrity tests."""

from __future__ import annotations

import unittest
from pathlib import Path

from qic_panel.data import load_dataset

ROOT = Path(__file__).resolve().parents[1]


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = load_dataset(ROOT)

    def test_counts(self) -> None:
        self.assertEqual(len(self.dataset.targets), 80)
        self.assertEqual(len(self.dataset.probes), 260)
        self.assertEqual(len(self.dataset.cover_edges), 80)
        self.assertEqual(len(self.dataset.covering_probes()), 65)
        self.assertEqual(self.dataset.total_weight, 224)

    def test_one_covering_probe_per_target(self) -> None:
        coverers = self.dataset.target_coverers()
        self.assertEqual(len(coverers), 80)
        self.assertTrue(all(len(v) == 1 for v in coverers.values()))

    def test_coverage_is_partition(self) -> None:
        coverage = self.dataset.coverage_matrix()
        targets = [t for ids in coverage.values() for t in ids]
        self.assertEqual(len(targets), len(set(targets)))

    def test_all_cover_edges_same_chromosome(self) -> None:
        for probe_id, target_ids in self.dataset.covering_probes().items():
            probe = self.dataset.probe_by_id[probe_id]
            for target_id in target_ids:
                self.assertEqual(
                    probe.chrom, self.dataset.target_by_id[target_id].chrom
                )

    def test_reference_statistics(self) -> None:
        stats = self.dataset.stats(ddof=1)
        self.assertAlmostEqual(stats.mean_gc, 0.5027923076923076, places=12)
        self.assertAlmostEqual(stats.std_gc, 0.08373023387135656, places=12)
        self.assertAlmostEqual(stats.mean_tm, 62.38211538461539, places=10)
        self.assertAlmostEqual(stats.std_tm, 3.3479451062571846, places=10)
        self.assertAlmostEqual(stats.mean_off, 0.05186923076923077, places=12)
        self.assertAlmostEqual(stats.std_off, 0.04414662975046814, places=12)

    def test_population_vs_sample_std(self) -> None:
        pop = self.dataset.stats(ddof=0)
        sample = self.dataset.stats(ddof=1)
        self.assertLess(pop.std_gc, sample.std_gc)
        self.assertAlmostEqual(pop.std_gc, 0.08356905906575766, places=12)

    def test_no_overlap_supplementation(self) -> None:
        # cover.csv has 80 edges; the coverage matrix must not add any more.
        self.assertEqual(
            sum(len(ids) for ids in self.dataset.coverage_matrix().values()), 80
        )

    def test_validate_clean(self) -> None:
        self.assertEqual(self.dataset.validate(), [])


if __name__ == "__main__":
    unittest.main()
