"""Chromosome decomposition.

On this dataset every ``cover.csv`` edge is same-chromosome, so the coverage
matrix is block diagonal by chromosome.  Coverage is therefore separable; only
the sequencing budget couples the blocks.  This module only partitions the
problem — it does not claim that block-diagonality is a novel insight.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

from ..data import Dataset
from ..objective import OfficialObjective


def partition_by_chromosome(dataset: Dataset) -> Dict[str, Tuple[str, ...]]:
    """Return ``chromosome -> sorted covering probe ids``."""
    buckets: Dict[str, List[str]] = defaultdict(list)
    for probe_id in dataset.covering_probe_ids():
        probe = dataset.probe_by_id[probe_id]
        buckets[probe.chrom].append(probe_id)
    return {chrom: tuple(sorted(ids)) for chrom, ids in sorted(buckets.items())}


def verify_same_chromosome(dataset: Dataset) -> bool:
    """True iff every cover edge links a probe and target on the same chromosome."""
    for probe_id, target_ids in dataset.covering_probes().items():
        probe = dataset.probe_by_id[probe_id]
        for target_id in target_ids:
            if dataset.target_by_id[target_id].chrom != probe.chrom:
                return False
    return True


def chromosome_summary(
    dataset: Dataset, objective: OfficialObjective
) -> List[Dict[str, object]]:
    """Per-chromosome probe/target/cost/weight summary."""
    partition = partition_by_chromosome(dataset)
    rows: List[Dict[str, object]] = []
    for chrom, probe_ids in partition.items():
        target_ids = set()
        cost = 0
        weight = 0
        benefit = 0.0
        for probe_id in probe_ids:
            probe = dataset.probe_by_id[probe_id]
            cost += probe.cost
            coeff = objective.coefficient(probe_id)
            benefit += coeff.linear * -1.0  # benefit = -linear
            for target_id in dataset.covering_probes()[probe_id]:
                target_ids.add(target_id)
                weight += dataset.target_by_id[target_id].clinical_weight
        rows.append(
            {
                "chromosome": chrom,
                "n_probes": len(probe_ids),
                "n_targets": len(target_ids),
                "total_cost": cost,
                "total_weight": weight,
                "total_benefit": benefit,
                "probe_ids": probe_ids,
            }
        )
    return rows
