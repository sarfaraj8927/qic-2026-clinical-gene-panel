"""General multi-coverer panel instances and a synthetic generator.

The track's provided ``cover.csv`` happens to give every target exactly one
covering probe.  Real panels are not like that: a target is usually covered by
several probes, so the coverage reward ``min(1, Cov_t)`` and the shaping term
``(Cov_t - 1)**2`` are genuinely non-linear in the selection.  This module
generates instances with controlled overlap so the general formulation,
heuristics and AI compression can be studied honestly.

The generated objects are ordinary :class:`qic_panel.data.Dataset` instances,
so they plug into the official evaluator unchanged.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from ..config import OfficialConfig
from ..data import Dataset, Probe, Target
from ..objective import OfficialObjective

CHROMS = [f"chr{i}" for i in range(1, 23)]


@dataclass(frozen=True)
class GeneratorSpec:
    """Parameters controlling a synthetic panel instance."""

    n_targets: int = 10
    n_probes: int = 18
    coverers_min: int = 1
    coverers_max: int = 3
    budget_fraction: float = 0.5
    non_covering_fraction: float = 0.12
    n_chromosomes: int = 6
    seed: int = 0

    def validate(self) -> None:
        if self.n_targets < 1 or self.n_probes < 1:
            raise ValueError("n_targets and n_probes must be positive")
        if not (1 <= self.coverers_min <= self.coverers_max):
            raise ValueError("need 1 <= coverers_min <= coverers_max")
        if not (0.0 < self.budget_fraction < 1.0):
            raise ValueError("budget_fraction must be in (0, 1)")
        if not (0.0 <= self.non_covering_fraction < 1.0):
            raise ValueError("non_covering_fraction must be in [0, 1)")
        if self.n_chromosomes < 1:
            raise ValueError("n_chromosomes must be positive")


@dataclass
class GeneratedInstance:
    dataset: Dataset
    config: OfficialConfig
    objective: OfficialObjective
    meta: Dict[str, object] = field(default_factory=dict)

    @property
    def budget(self) -> float:
        return self.config.budget

    @property
    def covering_probe_ids(self) -> Tuple[str, ...]:
        return self.dataset.covering_probe_ids()


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def generate_instance(spec: GeneratorSpec | None = None, **overrides: object) -> GeneratedInstance:
    """Generate a synthetic multi-coverer panel instance.

    ``coverers_min/coverers_max`` control how many probes cover each target.
    ``non_covering_fraction`` keeps some decoy probes that cover nothing, as in
    the real dataset (195 of 260 probes cover nothing).
    """
    spec = spec or GeneratorSpec()
    if overrides:
        payload = {**spec.__dict__, **overrides}
        spec = GeneratorSpec(**payload)
    spec.validate()

    rng = random.Random(spec.seed)
    chromosomes = CHROMS[: spec.n_chromosomes]

    # Probes are created first so that a target can only be covered by probes on
    # its own chromosome; the dataset validator rejects cross-chromosome edges.
    probes: List[Probe] = []
    for index in range(spec.n_probes):
        start = rng.randint(1_000_000, 48_000_000)
        length = rng.randint(80, 200)
        probes.append(
            Probe(
                probe_id=f"P{index:04d}",
                chrom=rng.choice(chromosomes),
                start=start,
                end=start + length,
                length=length,
                gc=_clamp(rng.gauss(0.50, 0.08), 0.20, 0.80),
                tm=_clamp(rng.gauss(62.0, 3.5), 50.0, 75.0),
                off_target=_clamp(rng.expovariate(1.0 / 0.05), 0.0, 0.50),
                cost=rng.randint(1, 4),
            )
        )

    probes_by_chrom: Dict[str, List[Probe]] = {chrom: [] for chrom in chromosomes}
    for probe in probes:
        probes_by_chrom[probe.chrom].append(probe)
    eligible = [c for c in chromosomes if len(probes_by_chrom[c]) >= spec.coverers_min]
    if not eligible:
        raise ValueError(
            "cannot place targets: no chromosome has at least "
            f"coverers_min={spec.coverers_min} probes; increase n_probes "
            "or lower coverers_min"
        )

    targets: List[Target] = []
    for index in range(spec.n_targets):
        chrom = rng.choice(eligible)
        start = rng.randint(1_000_000, 48_000_000)
        length = rng.randint(80, 400)
        targets.append(
            Target(
                target_id=f"T{index:04d}",
                chrom=chrom,
                start=start,
                end=start + length,
                clinical_weight=rng.randint(1, 5),
            )
        )

    edges: List[Tuple[str, str]] = []
    seen = set()
    for target in targets:
        k = rng.randint(spec.coverers_min, spec.coverers_max)
        k = min(k, len(probes_by_chrom[target.chrom]))
        chosen = rng.sample(probes_by_chrom[target.chrom], k)
        for probe in chosen:
            key = (probe.probe_id, target.target_id)
            if key not in seen:
                seen.add(key)
                edges.append(key)

    dataset = Dataset(targets, probes, edges, data_dir="<synthetic>")
    issues = dataset.validate()
    if issues:
        raise ValueError("generated dataset is invalid:\n  " + "\n  ".join(issues))

    covering_ids = dataset.covering_probe_ids()
    total_cost = sum(dataset.probe_by_id[pid].cost for pid in covering_ids)
    min_cost = min(dataset.probe_by_id[pid].cost for pid in covering_ids)
    budget = int(round(spec.budget_fraction * total_cost))
    budget = max(min_cost, min(budget, max(min_cost, total_cost - min_cost)))
    config = OfficialConfig(budget=float(budget))
    objective = OfficialObjective(dataset, config)

    meta: Dict[str, object] = {
        "generator": spec.__dict__.copy(),
        "n_covering_probes": len(covering_ids),
        "n_non_covering_probes": len(probes) - len(covering_ids),
        "total_covering_cost": total_cost,
        "budget": budget,
        "mean_coverers_per_target": (
            sum(len(v) for v in dataset.target_coverers().values()) / len(targets)
        ),
        "mean_targets_per_probe": (
            sum(len(v) for v in dataset.covering_probes().values()) / len(covering_ids)
        ),
    }
    return GeneratedInstance(dataset=dataset, config=config, objective=objective, meta=meta)


def generate_single_coverer_instance(
    n_targets: int = 60,
    n_probes: int | None = None,
    budget_fraction: float = 0.6,
    seed: int = 0,
    n_chromosomes: int = 21,
) -> GeneratedInstance:
    """Generate a large instance in the track's one-coverer-per-target regime."""
    n_probes = n_probes or n_targets + max(1, n_targets // 3)
    return generate_instance(
        GeneratorSpec(
            n_targets=n_targets,
            n_probes=n_probes,
            coverers_min=1,
            coverers_max=1,
            budget_fraction=budget_fraction,
            non_covering_fraction=0.15,
            n_chromosomes=n_chromosomes,
            seed=seed,
        )
    )
