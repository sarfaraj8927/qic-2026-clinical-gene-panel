"""Learned probe ranking for instance compression.

The ranker is deliberately small and dependency-free (NumPy only).  It maps
per-probe structural and sequence features to a *panel importance* label
derived from exact enumeration of small instances:

    label(p) = sum_{panels S} softmax(-Q(S)/T) * [p in S]

Panels close to the optimum therefore contribute more mass, which gives a
smooth target instead of a single binary optimal-panel membership.  The trained
model is used to keep the top-``m`` probes before the QUBO/quantum sampler runs.

This is the AI layer of the pipeline.  It is intentionally evaluated with a
train/test split by instance, so the reported compression quality measures
transfer to unseen panels rather than memorisation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..general.exact import enumerate_panels
from ..objective import OfficialObjective

FEATURE_NAMES: Tuple[str, ...] = (
    "cost",
    "quality",
    "off_z",
    "gc_z2",
    "tm_z2",
    "degree",
    "log_degree",
    "total_weight",
    "mean_weight",
    "max_weight",
    "mean_scarcity",
    "max_scarcity",
    "cost_per_target",
    "weight_per_cost",
    "quality_per_cost",
)


def probe_feature_matrix(
    objective: OfficialObjective,
    probes: Sequence[str] | None = None,
) -> Tuple[Tuple[str, ...], np.ndarray]:
    """Return ``(probe_ids, features)`` for the requested probes."""
    dataset = objective.dataset
    cfg = objective.config
    stats = dataset.stats(ddof=cfg.std_ddof)
    coverers = dataset.target_coverers()
    probe_ids = tuple(probes if probes is not None else dataset.covering_probe_ids())
    rows: List[List[float]] = []
    for pid in probe_ids:
        probe = dataset.probe_by_id[pid]
        coeff = objective.coefficient(pid)
        targets = list(dataset.coverage_matrix().get(pid, ()))
        weights = [dataset.target_by_id[tid].clinical_weight for tid in targets]
        k = len(targets)
        scarcity = [1.0 / max(1, len(coverers[tid])) for tid in targets]
        degree = max(1, k)
        rows.append(
            [
                float(probe.cost),
                float(coeff.quality),
                float(probe.off_target / stats.std_off),
                float(((probe.gc - stats.mean_gc) / stats.std_gc) ** 2),
                float(((probe.tm - stats.mean_tm) / stats.std_tm) ** 2),
                float(k),
                math.log1p(k),
                float(sum(weights)),
                float(np.mean(weights)) if weights else 0.0,
                float(max(weights)) if weights else 0.0,
                float(np.mean(scarcity)) if scarcity else 0.0,
                float(max(scarcity)) if scarcity else 0.0,
                float(probe.cost / degree),
                float(sum(weights) / max(1.0, probe.cost)),
                float(coeff.quality / max(1.0, probe.cost)),
            ]
        )
    return probe_ids, np.asarray(rows, dtype=np.float64)


def soft_importance_labels(
    objective: OfficialObjective,
    temperature: float = 5.0,
    max_probes: int = 20,
    probes: Sequence[str] | None = None,
) -> Tuple[Tuple[str, ...], np.ndarray]:
    """Boltzmann-weighted optimal-panel membership frequencies."""
    probe_ids = tuple(probes if probes is not None else objective.dataset.covering_probe_ids())
    q_values, masks = enumerate_panels(
        objective, max_probes=max_probes, probes=probe_ids
    )
    shifted = q_values - float(np.min(q_values))
    weights = np.exp(-shifted / max(temperature, 1e-9))
    weights /= weights.sum()
    frequencies = weights @ masks.astype(np.float64)
    return probe_ids, frequencies


def binary_importance_labels(
    objective: OfficialObjective,
    max_probes: int = 20,
    probes: Sequence[str] | None = None,
) -> Tuple[Tuple[str, ...], np.ndarray]:
    """Average membership over all exactly optimal panels.

    Ties are averaged rather than broken arbitrarily, so the label still
    contains information about interchangeable probes.
    """
    probe_ids = tuple(probes if probes is not None else objective.dataset.covering_probe_ids())
    q_values, masks = enumerate_panels(
        objective, max_probes=max_probes, probes=probe_ids
    )
    best = float(np.min(q_values))
    winners = masks[np.isclose(q_values, best, atol=1e-9, rtol=0.0)]
    frequencies = winners.astype(np.float64).mean(axis=0)
    return probe_ids, frequencies


@dataclass
class TrainingSet:
    X: np.ndarray
    y: np.ndarray
    instance_ids: np.ndarray
    feature_names: Tuple[str, ...] = FEATURE_NAMES

    def __len__(self) -> int:
        return int(self.X.shape[0])


def build_training_set(
    objectives: Sequence[OfficialObjective],
    temperature: float = 5.0,
    max_probes: int = 20,
    skip_oversized: bool = True,
    label_mode: str = "boltzmann",
) -> TrainingSet:
    if label_mode not in ("boltzmann", "binary"):
        raise ValueError("label_mode must be 'boltzmann' or 'binary'")
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    ids: List[np.ndarray] = []
    instance_index = 0
    for objective in objectives:
        if len(objective.dataset.covering_probe_ids()) > max_probes:
            if skip_oversized:
                continue
            raise ValueError(
                f"{len(objective.dataset.covering_probe_ids())} covering probes "
                f"exceeds max_probes={max_probes}"
            )
        probe_ids, X = probe_feature_matrix(objective)
        if label_mode == "binary":
            _, y = binary_importance_labels(
                objective, max_probes=max_probes, probes=probe_ids
            )
        else:
            _, y = soft_importance_labels(
                objective,
                temperature=temperature,
                max_probes=max_probes,
                probes=probe_ids,
            )
        xs.append(X)
        ys.append(y)
        ids.append(np.full(len(probe_ids), instance_index, dtype=np.int64))
        instance_index += 1
    if not xs:
        raise ValueError("no training instances within max_probes")
    return TrainingSet(
        X=np.vstack(xs),
        y=np.concatenate(ys),
        instance_ids=np.concatenate(ids),
    )


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2:
        return 0.0
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denom) if denom else 0.0


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return pearson(_rankdata(np.asarray(a)), _rankdata(np.asarray(b)))


class LinearRanker:
    """Ridge regression baseline on standardised features."""

    def __init__(self, l2: float = 1e-2) -> None:
        self.l2 = l2
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRanker":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ < 1e-12] = 1.0
        Z = (X - self.mean_) / self.scale_
        Z = np.hstack([Z, np.ones((Z.shape[0], 1))])
        reg = self.l2 * np.eye(Z.shape[1])
        reg[-1, -1] = 0.0
        solution = np.linalg.solve(Z.T @ Z + reg, Z.T @ y)
        self.weights_ = solution[:-1]
        self.bias_ = float(solution[-1])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.scale_ is not None and self.weights_ is not None
        Z = (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_
        return Z @ self.weights_ + self.bias_


class MLPRanker:
    """One-hidden-layer tanh MLP trained with Adam (NumPy only)."""

    def __init__(
        self,
        hidden: int = 16,
        lr: float = 0.01,
        epochs: int = 3000,
        l2: float = 1e-4,
        seed: int = 0,
    ) -> None:
        self.hidden = hidden
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.W1: np.ndarray | None = None
        self.b1: np.ndarray | None = None
        self.w2: np.ndarray | None = None
        self.b2: float = 0.0
        self.history_: List[float] = []

    def _standardise(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.scale_ is not None
        return (X - self.mean_) / self.scale_

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MLPRanker":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        rng = np.random.default_rng(self.seed)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ < 1e-12] = 1.0
        Z = self._standardise(X)
        n, d = Z.shape
        self.W1 = rng.normal(0.0, 1.0 / math.sqrt(max(1, d)), size=(d, self.hidden))
        self.b1 = np.zeros((1, self.hidden))
        self.w2 = rng.normal(0.0, 1.0 / math.sqrt(self.hidden), size=(self.hidden, 1))
        self.b2 = 0.0

        params = [self.W1, self.b1, self.w2, np.asarray([[self.b2]])]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for epoch in range(1, self.epochs + 1):
            H = np.tanh(Z @ self.W1 + self.b1)
            out = 1.0 / (1.0 + np.exp(-(H @ self.w2 + self.b2)))
            error = out - y
            loss = float(np.mean(error ** 2)) + self.l2 * (
                float(np.sum(self.W1 ** 2)) + float(np.sum(self.w2 ** 2))
            )
            self.history_.append(loss)

            dout = (2.0 / n) * error * out * (1.0 - out)
            dw2 = H.T @ dout + 2.0 * self.l2 * self.w2
            db2 = np.asarray([[float(dout.sum())]])
            dh = (dout @ self.w2.T) * (1.0 - H ** 2)
            dW1 = Z.T @ dh + 2.0 * self.l2 * self.W1
            db1 = dh.sum(axis=0, keepdims=True)

            grads = [dW1, db1, dw2, db2]
            for i, (param, grad) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1.0 - beta1) * grad
                v[i] = beta2 * v[i] + (1.0 - beta2) * (grad ** 2)
                m_hat = m[i] / (1.0 - beta1 ** epoch)
                v_hat = v[i] / (1.0 - beta2 ** epoch)
                param -= self.lr * m_hat / (np.sqrt(v_hat) + eps)
            self.W1, self.b1, self.w2 = params[0], params[1], params[2]
            self.b2 = float(np.asarray(params[3]).reshape(-1)[0])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.W1 is not None and self.w2 is not None
        Z = self._standardise(np.asarray(X, dtype=np.float64))
        H = np.tanh(Z @ self.W1 + self.b1)
        return (1.0 / (1.0 + np.exp(-(H @ self.w2 + self.b2)))).ravel()


@dataclass
class _Stump:
    feature: int
    threshold: float
    left: float
    right: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(X[:, self.feature] <= self.threshold, self.left, self.right)


class GradientBoostRanker:
    """Gradient-boosted regression stumps, implemented in NumPy.

    This is the nonlinear model used in the pipeline.  It is small enough to
    train in seconds on the exact-labelled synthetic panels, and it captures
    interactions such as "cheap probe with several high-weight targets" that a
    linear ranker cannot express.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        max_thresholds: int = 24,
        min_samples_leaf: int = 4,
        l2: float = 1e-3,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_thresholds = max_thresholds
        self.min_samples_leaf = min_samples_leaf
        self.l2 = l2
        self.base_: float = 0.0
        self.stumps_: List[_Stump] = []
        self.history_: List[float] = []

    def _best_stump(self, X: np.ndarray, residual: np.ndarray) -> _Stump:
        n, d = X.shape
        best = None
        for feature in range(d):
            column = X[:, feature]
            unique = np.unique(column)
            if len(unique) < 2:
                continue
            if len(unique) > self.max_thresholds:
                quantiles = np.linspace(0.0, 1.0, self.max_thresholds + 2)[1:-1]
                thresholds = np.unique(np.quantile(column, quantiles))
            else:
                thresholds = (unique[:-1] + unique[1:]) / 2.0
            for threshold in thresholds:
                left = column <= threshold
                n_left = int(left.sum())
                n_right = n - n_left
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                r_left = residual[left]
                r_right = residual[~left]
                left_value = float(r_left.mean())
                right_value = float(r_right.mean())
                sse = float(((r_left - left_value) ** 2).sum() + ((r_right - right_value) ** 2).sum())
                sse += self.l2 * (left_value ** 2 + right_value ** 2)
                if best is None or sse < best[0]:
                    best = (sse, _Stump(feature, float(threshold), left_value, right_value))
        if best is None:
            return _Stump(0, float("-inf"), float(residual.mean()), float(residual.mean()))
        return best[1]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostRanker":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.base_ = float(y.mean())
        prediction = np.full(len(y), self.base_, dtype=np.float64)
        self.stumps_ = []
        for _ in range(self.n_estimators):
            residual = y - prediction
            stump = self._best_stump(X, residual)
            self.stumps_.append(stump)
            prediction += self.learning_rate * stump.predict(X)
            self.history_.append(float(np.mean((y - prediction) ** 2)))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        prediction = np.full(X.shape[0], self.base_, dtype=np.float64)
        for stump in self.stumps_:
            prediction += self.learning_rate * stump.predict(X)
        return prediction


def evaluate_ranking(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probe_ids: Sequence[str],
    top_fractions: Sequence[float] = (0.25, 0.5, 0.75),
) -> Dict[str, float]:
    metrics: Dict[str, float] = {
        "pearson": pearson(y_true, y_pred),
        "spearman": spearman(y_true, y_pred),
    }
    order = np.argsort(-np.asarray(y_pred))
    n = len(order)
    for fraction in top_fractions:
        k = max(1, int(round(fraction * n)))
        top = order[:k]
        metrics[f"top_{fraction:.2f}_mean_importance"] = float(np.mean(np.asarray(y_true)[top]))
        metrics[f"top_{fraction:.2f}_positive_rate"] = float(np.mean(np.asarray(y_true)[top] > 0.0))
    return metrics
