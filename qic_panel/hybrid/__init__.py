"""Chromosome-decomposed hybrid solvers (honest, measured comparison)."""

from __future__ import annotations

from .chromosome import (
    chromosome_summary,
    partition_by_chromosome,
    verify_same_chromosome,
)
from .lagrangian import build_tables, solve_lagrangian
from .qaoa import QAOAResult, qaoa_solve

__all__ = [
    "partition_by_chromosome",
    "verify_same_chromosome",
    "chromosome_summary",
    "build_tables",
    "solve_lagrangian",
    "QAOAResult",
    "qaoa_solve",
]
