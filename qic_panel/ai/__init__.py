"""AI components: learned probe ranking and instance compression."""

from __future__ import annotations

from .compress import coverage_aware_selection, normalise_scores
from .ranker import (
    FEATURE_NAMES,
    GradientBoostRanker,
    LinearRanker,
    MLPRanker,
    TrainingSet,
    binary_importance_labels,
    build_training_set,
    evaluate_ranking,
    pearson,
    probe_feature_matrix,
    soft_importance_labels,
    spearman,
)

__all__ = [
    "coverage_aware_selection",
    "normalise_scores",
    "FEATURE_NAMES",
    "GradientBoostRanker",
    "LinearRanker",
    "MLPRanker",
    "TrainingSet",
    "binary_importance_labels",
    "build_training_set",
    "evaluate_ranking",
    "pearson",
    "probe_feature_matrix",
    "soft_importance_labels",
    "spearman",
]
