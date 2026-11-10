"""LightGBM-based learned filter (M5).

Features per candidate pair:
- NLI contradiction scores: max, mean, top-p, for forward and reverse directions
- Embedding cosine similarity
- Character lengths of both texts and their shorter/longer ratio
- Character-trigram Jaccard overlap (not named-entity recognition)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import GroupKFold

from ..schemas import Record


ThresholdMetric = Callable[[np.ndarray, np.ndarray, np.ndarray], float]


def _char_ngrams(text: str, n: int = 3) -> set[str]:
    text = text.replace(" ", "")
    return {text[i : i + n] for i in range(max(0, len(text) - n + 1))}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


@dataclass
class FeatureVector:
    nli_fwd_max: float = 0.0
    nli_fwd_mean: float = 0.0
    nli_fwd_topp: float = 0.0
    nli_rev_max: float = 0.0
    nli_rev_mean: float = 0.0
    nli_rev_topp: float = 0.0
    cos_sim: float = 0.0
    len_a: float = 0.0
    len_b: float = 0.0
    len_ratio: float = 0.0
    ngram_jaccard: float = 0.0

    def as_array(self) -> np.ndarray:
        return np.array(
            [
                self.nli_fwd_max,
                self.nli_fwd_mean,
                self.nli_fwd_topp,
                self.nli_rev_max,
                self.nli_rev_mean,
                self.nli_rev_topp,
                self.cos_sim,
                self.len_a,
                self.len_b,
                self.len_ratio,
                self.ngram_jaccard,
            ],
            dtype=np.float32,
        )


def build_features(
    records_by_id: dict[str, Record],
    pairs: list[tuple[str, str]],
    nli_scores_fwd: dict[tuple[str, str], dict[str, float]],
    nli_scores_rev: dict[tuple[str, str], dict[str, float]],
    cos_sims: dict[tuple[str, str], float],
) -> np.ndarray:
    rows = []
    for pair in pairs:
        a, b = pair
        ra, rb = records_by_id[a], records_by_id[b]
        fwd = nli_scores_fwd.get(pair, {})
        rev = nli_scores_rev.get(pair, {})
        la, lb = len(ra.text), len(rb.text)
        fv = FeatureVector(
            nli_fwd_max=fwd.get("max", 0.0),
            nli_fwd_mean=fwd.get("mean", 0.0),
            nli_fwd_topp=fwd.get("topp", 0.0),
            nli_rev_max=rev.get("max", 0.0),
            nli_rev_mean=rev.get("mean", 0.0),
            nli_rev_topp=rev.get("topp", 0.0),
            cos_sim=cos_sims.get(pair, 0.0),
            len_a=float(la),
            len_b=float(lb),
            len_ratio=float(min(la, lb)) / float(max(la, lb)) if max(la, lb) > 0 else 0.0,
            ngram_jaccard=_jaccard(_char_ngrams(ra.text), _char_ngrams(rb.text)),
        )
        rows.append(fv.as_array())
    return np.vstack(rows) if rows else np.zeros((0, 11), dtype=np.float32)


@dataclass
class LearnedFilterConfig:
    params: dict[str, Any] = field(
        default_factory=lambda: {
            "objective": "binary",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_data_in_leaf": 5,
            "verbose": -1,
        }
    )
    num_boost_round: int = 200
    threshold: float = 0.5


class LearnedFilter:
    def __init__(self, config: LearnedFilterConfig) -> None:
        self.config = config
        self.model: lgb.Booster | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        train_set = lgb.Dataset(X, label=y)
        self.model = lgb.train(self.config.params, train_set, num_boost_round=self.config.num_boost_round)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None, "LearnedFilter.fit() must be called first"
        return self.model.predict(X)

    def cross_val_predict(
        self,
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray,
        n_splits: int = 5,
    ) -> np.ndarray:
        """GroupKFold OOF predictions to avoid leakage between perturbed pairs."""
        oof = np.zeros_like(y, dtype=np.float32)
        gkf = GroupKFold(n_splits=n_splits)
        for tr, va in gkf.split(X, y, groups):
            m = lgb.train(
                self.config.params,
                lgb.Dataset(X[tr], label=y[tr]),
                num_boost_round=self.config.num_boost_round,
            )
            oof[va] = m.predict(X[va])
        return oof


@dataclass(frozen=True)
class NestedThresholdResult:
    """Leakage-free decisions made with an inner-CV threshold per outer fold."""

    probabilities: np.ndarray
    decisions: np.ndarray
    outer_fold: np.ndarray
    fold_thresholds: tuple[float, ...]
    inner_mean_f1: tuple[float, ...]
    inner_fold_f1: tuple[tuple[float, ...], ...]


def pair_f1_with_missing_gold(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    gold_positive_count_by_group: Mapping[str, int] | None = None,
) -> float:
    """Pair F1, optionally counting gold pairs absent from candidate generation.

    ``y_true`` covers candidate pairs only.  When a candidate generator misses a
    gold pair, that pair must still count as a false negative while selecting a
    threshold.  ``gold_positive_count_by_group`` supplies the complete number of
    gold pairs assigned to each document group.
    """

    yt = np.asarray(y_true, dtype=bool)
    yp = np.asarray(y_pred, dtype=bool)
    tp = int(np.sum(yt & yp))
    fp = int(np.sum(~yt & yp))
    fn = int(np.sum(yt & ~yp))
    if gold_positive_count_by_group is not None:
        candidate_positive_by_group: dict[str, int] = {}
        for group, is_positive in zip(groups, yt):
            if is_positive:
                key = str(group)
                candidate_positive_by_group[key] = (
                    candidate_positive_by_group.get(key, 0) + 1
                )
        for group in np.unique(groups):
            key = str(group)
            fn += max(
                0,
                int(gold_positive_count_by_group.get(key, 0))
                - candidate_positive_by_group.get(key, 0),
            )
    return 2.0 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


def group_max_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
) -> float:
    """F1 after max/any pooling pair decisions within each document group."""

    gold: list[bool] = []
    pred: list[bool] = []
    for group in np.unique(groups):
        mask = groups == group
        gold.append(bool(np.any(np.asarray(y_true)[mask] > 0)))
        pred.append(bool(np.any(np.asarray(y_pred)[mask] > 0)))
    yt = np.asarray(gold, dtype=bool)
    yp = np.asarray(pred, dtype=bool)
    tp = int(np.sum(yt & yp))
    fp = int(np.sum(~yt & yp))
    fn = int(np.sum(yt & ~yp))
    return 2.0 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


def select_threshold_by_validation_folds(
    scores: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    fold_ids: np.ndarray,
    thresholds: Sequence[float],
    metric: ThresholdMetric,
) -> tuple[float, float, tuple[float, ...]]:
    """Choose the threshold maximizing mean validation-fold F1.

    Ties are resolved toward the first threshold supplied.  Callers therefore
    pass an ascending grid to retain the higher-recall operating point used by
    the original sweep scripts.
    """

    if not thresholds:
        raise ValueError("thresholds must not be empty")
    folds = np.unique(fold_ids)
    if len(folds) < 2:
        raise ValueError("at least two validation folds are required")

    best_threshold = float(thresholds[0])
    best_mean = -np.inf
    best_fold_scores: tuple[float, ...] = ()
    for threshold in thresholds:
        per_fold = tuple(
            metric(
                y[fold_ids == fold],
                scores[fold_ids == fold] >= float(threshold),
                groups[fold_ids == fold],
            )
            for fold in folds
        )
        mean_f1 = float(np.mean(per_fold))
        if mean_f1 > best_mean:
            best_threshold = float(threshold)
            best_mean = mean_f1
            best_fold_scores = per_fold
    return best_threshold, best_mean, best_fold_scores


def nested_group_threshold_predictions(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    outer_oof_scores: np.ndarray,
    thresholds: Sequence[float],
    config: LearnedFilterConfig,
    metric: ThresholdMetric,
    n_splits: int = 5,
    n_inner_splits: int | None = None,
) -> NestedThresholdResult:
    """Select thresholds with inner GroupKFold and apply them to outer OOF scores.

    The cached ``outer_oof_scores`` are safe to reuse because every score was
    produced by a model that excluded its complete outer fold.  Scores used for
    threshold selection are recomputed inside the corresponding outer training
    partition, so no model involved in threshold selection has seen that outer
    test fold.
    """

    X = np.asarray(X)
    y = np.asarray(y)
    groups = np.asarray(groups)
    outer_oof_scores = np.asarray(outer_oof_scores)
    n = len(y)
    if not (len(X) == len(groups) == len(outer_oof_scores) == n):
        raise ValueError("X, y, groups, and outer_oof_scores must have equal length")
    n_groups = len(np.unique(groups))
    outer_splits = min(int(n_splits), n_groups)
    if outer_splits < 2:
        raise ValueError("at least two groups are required")

    decisions = np.zeros(n, dtype=bool)
    outer_fold_ids = np.full(n, -1, dtype=np.int32)
    selected: list[float] = []
    means: list[float] = []
    fold_scores: list[tuple[float, ...]] = []
    outer_cv = GroupKFold(n_splits=outer_splits)

    for outer_fold, (outer_train, outer_test) in enumerate(
        outer_cv.split(X, y, groups)
    ):
        train_groups = groups[outer_train]
        unique_train_groups = len(np.unique(train_groups))
        requested_inner = n_inner_splits or (outer_splits - 1)
        inner_splits = min(int(requested_inner), unique_train_groups)
        if inner_splits < 2:
            raise ValueError("each outer training partition needs at least two groups")

        inner_scores = np.zeros(len(outer_train), dtype=np.float64)
        inner_fold_ids = np.full(len(outer_train), -1, dtype=np.int32)
        inner_cv = GroupKFold(n_splits=inner_splits)
        for inner_fold, (inner_train, inner_valid) in enumerate(
            inner_cv.split(X[outer_train], y[outer_train], train_groups)
        ):
            model = lgb.train(
                config.params,
                lgb.Dataset(
                    X[outer_train[inner_train]], label=y[outer_train[inner_train]]
                ),
                num_boost_round=config.num_boost_round,
            )
            inner_scores[inner_valid] = model.predict(X[outer_train[inner_valid]])
            inner_fold_ids[inner_valid] = inner_fold

        threshold, mean_f1, per_fold = select_threshold_by_validation_folds(
            inner_scores,
            y[outer_train],
            train_groups,
            inner_fold_ids,
            thresholds,
            metric,
        )
        decisions[outer_test] = outer_oof_scores[outer_test] >= threshold
        outer_fold_ids[outer_test] = outer_fold
        selected.append(threshold)
        means.append(mean_f1)
        fold_scores.append(per_fold)

    return NestedThresholdResult(
        probabilities=outer_oof_scores.astype(np.float64, copy=True),
        decisions=decisions,
        outer_fold=outer_fold_ids,
        fold_thresholds=tuple(selected),
        inner_mean_f1=tuple(means),
        inner_fold_f1=tuple(fold_scores),
    )
