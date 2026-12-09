"""Classical solvers and the shared :class:`Solution` type."""

from __future__ import annotations

from .base import Solution
from .exact import (
    Item,
    build_items,
    min_q_by_weight,
    pareto_frontier,
    solve_exact,
)
from .greedy import solve_greedy
from .annealing import solve_sa
from .ilp import solve_ilp

__all__ = [
    "Solution",
    "Item",
    "build_items",
    "solve_exact",
    "min_q_by_weight",
    "pareto_frontier",
    "solve_greedy",
    "solve_sa",
    "solve_ilp",
]
