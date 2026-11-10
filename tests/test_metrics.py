from bigdata2026.schemas import ContradictionPair
from bigdata2026.metrics import bootstrap_f1_ci, detection_scores


def _pair(a, b):
    return ContradictionPair(id_a=a, id_b=b)


def test_perfect_detection():
    gold = [_pair("1", "2"), _pair("3", "4")]
    pred = [_pair("2", "1"), _pair("3", "4")]  # order-insensitive
    s = detection_scores(pred, gold)
    assert s.precision == 1.0
    assert s.recall == 1.0
    assert s.f1 == 1.0


def test_partial_detection():
    gold = [_pair("1", "2"), _pair("3", "4"), _pair("5", "6")]
    pred = [_pair("1", "2"), _pair("7", "8")]
    s = detection_scores(pred, gold)
    assert s.tp == 1 and s.fp == 1 and s.fn == 2
    assert abs(s.precision - 0.5) < 1e-9
    assert abs(s.recall - 1 / 3) < 1e-9


def test_bootstrap_ci_runs():
    gold = [_pair(str(i), str(i + 100)) for i in range(20)]
    pred = gold[:15]
    lo, hi = bootstrap_f1_ci(pred, gold, n_resamples=200, seed=0)
    assert 0.0 <= lo <= hi <= 1.0
