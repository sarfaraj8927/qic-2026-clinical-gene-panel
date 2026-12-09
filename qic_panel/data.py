"""Dataset loading and integrity checks.

Coverage comes **only** from ``cover.csv``.  The previous framework supplemented
the coverage matrix with genomic-interval overlaps; that path is deliberately
removed here because it is not part of the track definition (and, on this
dataset, it adds no edges at all).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

TARGETS_FILE = "targets.csv"
PROBES_FILE = "probes.csv"
COVER_FILE = "cover.csv"


@dataclass(frozen=True)
class Target:
    target_id: str
    chrom: str
    start: int
    end: int
    clinical_weight: int

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class Probe:
    probe_id: str
    chrom: str
    start: int
    end: int
    length: int
    gc: float
    tm: float
    off_target: float
    cost: int


@dataclass(frozen=True)
class ProbeStats:
    """Reference statistics over all candidate probes."""

    n_probes: int
    n_targets: int
    n_covering_probes: int
    mean_gc: float
    std_gc: float
    mean_tm: float
    std_tm: float
    mean_off: float
    std_off: float
    total_weight: int

    def as_dict(self) -> Dict[str, float]:
        return {
            "n_probes": self.n_probes,
            "n_targets": self.n_targets,
            "n_covering_probes": self.n_covering_probes,
            "mean_gc": self.mean_gc,
            "std_gc": self.std_gc,
            "mean_tm": self.mean_tm,
            "std_tm": self.std_tm,
            "mean_off": self.mean_off,
            "std_off": self.std_off,
            "total_weight": self.total_weight,
        }


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _std(values: Sequence[float], ddof: int) -> float:
    n = len(values)
    if n - ddof <= 0:
        raise ValueError("not enough values for the requested ddof")
    mu = _mean(values)
    return math.sqrt(sum((v - mu) ** 2 for v in values) / (n - ddof))


class Dataset:
    """Immutable view of the three track CSV files."""

    def __init__(
        self,
        targets: Sequence[Target],
        probes: Sequence[Probe],
        cover_edges: Sequence[Tuple[str, str]],
        data_dir: str | Path = ".",
    ) -> None:
        self.targets: Tuple[Target, ...] = tuple(targets)
        self.probes: Tuple[Probe, ...] = tuple(probes)
        self.cover_edges: Tuple[Tuple[str, str], ...] = tuple(cover_edges)
        self.data_dir = Path(data_dir)

        self.target_by_id: Dict[str, Target] = {t.target_id: t for t in self.targets}
        self.probe_by_id: Dict[str, Probe] = {p.probe_id: p for p in self.probes}
        if len(self.target_by_id) != len(self.targets):
            raise ValueError("duplicate target_id in targets.csv")
        if len(self.probe_by_id) != len(self.probes):
            raise ValueError("duplicate probe_id in probes.csv")

        # probe_id -> ordered target ids (cover.csv only)
        covering: Dict[str, List[str]] = {}
        coverers: Dict[str, List[str]] = {}
        seen = set()
        for probe_id, target_id in self.cover_edges:
            if probe_id not in self.probe_by_id:
                raise ValueError(f"cover.csv references unknown probe {probe_id!r}")
            if target_id not in self.target_by_id:
                raise ValueError(f"cover.csv references unknown target {target_id!r}")
            key = (probe_id, target_id)
            if key in seen:
                raise ValueError(f"duplicate cover edge {key!r}")
            seen.add(key)
            covering.setdefault(probe_id, []).append(target_id)
            coverers.setdefault(target_id, []).append(probe_id)

        self._covering_probes: Dict[str, Tuple[str, ...]] = {
            pid: tuple(tids) for pid, tids in covering.items()
        }
        self._target_coverers: Dict[str, Tuple[str, ...]] = {
            tid: tuple(pids) for tid, pids in coverers.items()
        }
        self._stats: ProbeStats | None = None

    # ------------------------------------------------------------------ views
    @property
    def total_weight(self) -> int:
        return sum(t.clinical_weight for t in self.targets)

    def coverage_matrix(self) -> Dict[str, Tuple[str, ...]]:
        """Return ``probe_id -> covered target ids`` using ``cover.csv`` only."""
        return dict(self._covering_probes)

    def covering_probes(self) -> Dict[str, Tuple[str, ...]]:
        return dict(self._covering_probes)

    def target_coverers(self) -> Dict[str, Tuple[str, ...]]:
        return dict(self._target_coverers)

    def covering_probe_ids(self) -> Tuple[str, ...]:
        return tuple(sorted(self._covering_probes))

    def stats(self, ddof: int = 1) -> ProbeStats:
        if self._stats is not None and ddof == 1:
            return self._stats
        gcs = [p.gc for p in self.probes]
        tms = [p.tm for p in self.probes]
        offs = [p.off_target for p in self.probes]
        stats = ProbeStats(
            n_probes=len(self.probes),
            n_targets=len(self.targets),
            n_covering_probes=len(self._covering_probes),
            mean_gc=_mean(gcs),
            std_gc=_std(gcs, ddof),
            mean_tm=_mean(tms),
            std_tm=_std(tms, ddof),
            mean_off=_mean(offs),
            std_off=_std(offs, ddof),
            total_weight=self.total_weight,
        )
        if ddof == 1:
            self._stats = stats
        return stats

    # -------------------------------------------------------------- integrity
    def validate(self) -> List[str]:
        """Return a list of integrity problems (empty means valid)."""
        issues: List[str] = []
        if not self.targets:
            issues.append("no targets loaded")
        if not self.probes:
            issues.append("no probes loaded")
        if not self.cover_edges:
            issues.append("no cover edges loaded")

        for t in self.targets:
            if t.clinical_weight < 0:
                issues.append(f"target {t.target_id} has negative weight")
            if t.end < t.start:
                issues.append(f"target {t.target_id} has end < start")
        for p in self.probes:
            if p.cost < 0:
                issues.append(f"probe {p.probe_id} has negative cost")
            if p.length <= 0:
                issues.append(f"probe {p.probe_id} has non-positive length")
            if not (0.0 <= p.gc <= 1.0):
                issues.append(f"probe {p.probe_id} has GC outside [0,1]")
            if p.off_target < 0:
                issues.append(f"probe {p.probe_id} has negative off-target rate")

        # Every target should be coverable; every cover edge must be same-chrom.
        for t in self.targets:
            if t.target_id not in self._target_coverers:
                issues.append(f"target {t.target_id} has no covering probe")
        for probe_id, target_ids in self._covering_probes.items():
            p = self.probe_by_id[probe_id]
            for target_id in target_ids:
                t = self.target_by_id[target_id]
                if p.chrom != t.chrom:
                    issues.append(
                        f"cover edge {probe_id}->{target_id} crosses chromosomes "
                        f"({p.chrom} vs {t.chrom})"
                    )
        return issues


def _read_rows(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header")
        return list(reader)


def load_dataset(data_dir: str | Path = ".") -> Dataset:
    """Load and validate the three track CSV files from ``data_dir``."""
    data_dir = Path(data_dir)
    targets = [
        Target(
            target_id=row["target_id"].strip(),
            chrom=row["chr"].strip(),
            start=int(row["start"]),
            end=int(row["end"]),
            clinical_weight=int(row["clinical_weight"]),
        )
        for row in _read_rows(data_dir / TARGETS_FILE)
    ]
    probes = [
        Probe(
            probe_id=row["probe_id"].strip(),
            chrom=row["chr"].strip(),
            start=int(row["start"]),
            end=int(row["end"]),
            length=int(row["length"]),
            gc=float(row["GC"]),
            tm=float(row["Tm"]),
            off_target=float(row["off_target"]),
            cost=int(row["cost"]),
        )
        for row in _read_rows(data_dir / PROBES_FILE)
    ]
    edges: List[Tuple[str, str]] = []
    for row in _read_rows(data_dir / COVER_FILE):
        covers = int(float(row["covers"]))
        if covers not in (0, 1):
            raise ValueError(f"cover.csv has non-binary covers value {covers!r}")
        if covers == 1:
            edges.append((row["probe_id"].strip(), row["target_id"].strip()))

    dataset = Dataset(targets, probes, edges, data_dir=data_dir)
    issues = dataset.validate()
    if issues:
        raise ValueError("dataset validation failed:\n  " + "\n  ".join(issues))
    return dataset
