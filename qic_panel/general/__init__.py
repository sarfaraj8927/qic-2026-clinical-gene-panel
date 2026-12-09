"""General multi-coverer instances, exact ground truth and QUBO encodings."""

from __future__ import annotations

from .instances import (
    GeneratedInstance,
    GeneratorSpec,
    generate_instance,
    generate_single_coverer_instance,
)
from .kernel import KernelResult, exact_kernel
from .exact import (
    enumerate_panels,
    mask_to_panel,
    near_optimal_labels,
    solve_general_exact,
)
from .qubo import (
    GeneralQUBO,
    build_general_qubo,
    default_coverage_penalty,
    general_qubo_energy,
)
from .solvers import greedy_general, local_search_general, solve_general_sa

__all__ = [
    "KernelResult",
    "exact_kernel",
    "GeneratedInstance",
    "GeneratorSpec",
    "generate_instance",
    "generate_single_coverer_instance",
    "enumerate_panels",
    "mask_to_panel",
    "near_optimal_labels",
    "solve_general_exact",
    "GeneralQUBO",
    "build_general_qubo",
    "default_coverage_penalty",
    "general_qubo_energy",
    "greedy_general",
    "local_search_general",
    "solve_general_sa",
]
