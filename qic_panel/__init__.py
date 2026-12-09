"""QIC-2026 Clinical Gene Panel Design — validated reference implementation.

The package implements the *official* Aqora/Sidra Medicine objective for the
Clinical Gene Panel Design track, together with exact classical benchmarks and
an honest chromosome-decomposed hybrid solver.

Public entry points
-------------------
``qic_panel.config.OfficialConfig``
    Official coefficients and budget.
``qic_panel.data.load_dataset``
    Load ``targets.csv``, ``probes.csv`` and ``cover.csv`` (coverage from
    ``cover.csv`` only).
``qic_panel.objective.OfficialObjective``
    Exact ``Q(x)`` and the graded KPIs.
``qic_panel.solvers.exact.solve_exact``
    Exact 0/1 knapsack ground truth (dynamic programming).
"""

from __future__ import annotations

from .config import OfficialConfig
from .data import Dataset, Probe, Target, load_dataset
from .objective import Evaluation, OfficialObjective

__all__ = [
    "OfficialConfig",
    "Dataset",
    "Probe",
    "Target",
    "load_dataset",
    "Evaluation",
    "OfficialObjective",
]

__version__ = "1.0.0"
