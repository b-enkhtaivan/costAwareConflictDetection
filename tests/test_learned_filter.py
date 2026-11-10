import numpy as np

from bigdata2026.stages.learned_filter import (
    group_max_f1,
    pair_f1_with_missing_gold,
    select_threshold_by_validation_folds,
)


def test_pair_f1_counts_gold_missed_by_candidate_generation() -> None:
    score = pair_f1_with_missing_gold(
        np.array([1, 0]),
        np.array([1, 0]),
        np.array(["doc", "doc"]),
        {"doc": 2},
    )
    assert score == 2 / 3


def test_group_max_f1_uses_one_decision_per_group() -> None:
    score = group_max_f1(
        np.array([1, 1, 0, 0]),
        np.array([0, 1, 0, 0]),
        np.array(["positive", "positive", "negative", "negative"]),
    )
    assert score == 1.0


def test_threshold_is_selected_by_mean_validation_fold_f1() -> None:
    scores = np.array([0.8, 0.6, 0.65, 0.4])
    y = np.array([1, 0, 1, 0])
    groups = np.array(["a", "b", "c", "d"])
    folds = np.array([0, 0, 1, 1])

    threshold, mean_f1, per_fold = select_threshold_by_validation_folds(
        scores,
        y,
        groups,
        folds,
        [0.5, 0.7],
        lambda yt, yp, gs: pair_f1_with_missing_gold(yt, yp, gs),
    )

    assert threshold == 0.5
    assert np.isclose(mean_f1, 5 / 6)
    assert np.allclose(per_fold, (2 / 3, 1.0))

