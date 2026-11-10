"""Detection metrics, bootstrap CIs, and paired significance tests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import wilcoxon

from .schemas import ContradictionPair


def _pair_set(pairs: list[ContradictionPair]) -> set[frozenset[str]]:
    return {frozenset({p.id_a, p.id_b}) for p in pairs}


@dataclass
class DetectionScores:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int


def detection_scores(
    predicted: list[ContradictionPair],
    gold: list[ContradictionPair],
) -> DetectionScores:
    p_set = _pair_set(predicted)
    g_set = _pair_set(gold)
    tp = len(p_set & g_set)
    fp = len(p_set - g_set)
    fn = len(g_set - p_set)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return DetectionScores(precision, recall, f1, tp, fp, fn)


def bootstrap_f1_ci(
    predicted: list[ContradictionPair],
    gold: list[ContradictionPair],
    n_resamples: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Bootstrap CI for F1.

    Resamples over the union of predicted and gold pairs with replacement.
    Each item carries (is_pred, is_gold) labels so that TP/FP/FN counts are
    consistent on every resample (the previous version resampled gold only
    and reused the full prediction set, which under-counted FP variance and
    produced CIs that did not bracket the point estimate).
    """
    rng = np.random.default_rng(seed)
    p_set = _pair_set(predicted)
    g_set = _pair_set(gold)
    universe = list(p_set | g_set)
    if not universe:
        return (0.0, 0.0)
    is_pred = np.array([1 if u in p_set else 0 for u in universe], dtype=np.int32)
    is_gold = np.array([1 if u in g_set else 0 for u in universe], dtype=np.int32)
    n = len(universe)
    f1s = np.empty(n_resamples, dtype=np.float64)
    for k in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        ip = is_pred[idx]
        ig = is_gold[idx]
        tp = int(np.sum(ip & ig))
        fp = int(np.sum(ip & (1 - ig)))
        fn = int(np.sum((1 - ip) & ig))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s[k] = (
            2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        )
    lo = float(np.quantile(f1s, alpha / 2))
    hi = float(np.quantile(f1s, 1 - alpha / 2))
    return lo, hi


def paired_wilcoxon(
    metric_a: list[float], metric_b: list[float]
) -> tuple[float, float]:
    """Paired Wilcoxon signed-rank test. Returns (statistic, p-value)."""
    stat, p = wilcoxon(metric_a, metric_b, zero_method="wilcox", correction=False)
    return float(stat), float(p)
