from bigdata2026.analysis.failure_cases import sample_failures
from bigdata2026.analysis.pareto import RunPoint, pareto_front
from bigdata2026.analysis.type_classify import classify_pair
from bigdata2026.schemas import ContradictionPair, Dataset, Record


def test_pareto_front_basic():
    pts = [
        RunPoint("a", f1=0.5, usd=1.0, tokens=0, latency_ms=0),
        RunPoint("b", f1=0.6, usd=2.0, tokens=0, latency_ms=0),  # not dominated
        RunPoint("c", f1=0.55, usd=3.0, tokens=0, latency_ms=0),  # dominated by b
        RunPoint("d", f1=0.7, usd=5.0, tokens=0, latency_ms=0),  # not dominated
    ]
    front = pareto_front(pts)
    names = {p.name for p in front}
    assert names == {"a", "b", "d"}


def test_classify_pair_numeric_and_negation():
    tags = classify_pair("売上は100億円である。", "売上は150億円である。")
    assert tags.numeric is True
    tags = classify_pair("彼は学生である。", "彼は学生ではない。")
    assert tags.negation is True


def test_classify_pair_other_when_identical():
    tags = classify_pair("こんにちは。", "こんにちは。")
    assert tags.labels == ["other"]


def test_failure_cases_writes(tmp_path):
    recs = [Record(id=str(i), text=f"t{i}") for i in range(6)]
    ds = Dataset(
        name="x",
        records=recs,
        gold_pairs=[ContradictionPair(id_a="0", id_b="1"), ContradictionPair(id_a="2", id_b="3")],
    )
    pred = [
        ContradictionPair(id_a="0", id_b="1"),  # TP
        ContradictionPair(id_a="4", id_b="5"),  # FP
        # FN: (2,3) missing
    ]
    out = tmp_path / "failures.jsonl"
    info = sample_failures(ds, pred, out, n_per_class=10, seed=0)
    assert info["n_fp"] == 1
    assert info["n_fn"] == 1
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
