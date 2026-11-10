import json

from bigdata2026.cost_logger import CostLogger, estimate_usd


def test_estimate_usd_known_model():
    # gpt-4o-mini: 0.15 in, 0.60 out per 1M tokens
    usd = estimate_usd("gpt-4o-mini", in_tokens=1_000_000, out_tokens=0)
    assert abs(usd - 0.15) < 1e-9
    usd = estimate_usd("gpt-4o-mini", in_tokens=0, out_tokens=1_000_000)
    assert abs(usd - 0.60) < 1e-9


def test_estimate_usd_unknown_model_is_zero():
    assert estimate_usd("unknown-model", in_tokens=1000, out_tokens=1000) == 0.0


def test_logger_writes_and_summarizes(tmp_path):
    log = CostLogger(tmp_path / "cost.jsonl")
    log.log(stage="llm_judge", model="gpt-4o-mini", in_tokens=100, out_tokens=10, wall_ms=12.3)
    log.log(stage="llm_judge", model="gpt-4o-mini", in_tokens=50, out_tokens=5, wall_ms=4.5)
    log.log(stage="nli", model="bert-jsnli", in_tokens=512, out_tokens=0, wall_ms=8.0)

    lines = (tmp_path / "cost.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    parsed = [json.loads(line) for line in lines]
    assert {p["stage"] for p in parsed} == {"llm_judge", "nli"}

    summary = log.summary()
    key = "llm_judge::gpt-4o-mini"
    assert summary[key]["calls"] == 2
    assert summary[key]["in_tokens"] == 150
    assert summary[key]["out_tokens"] == 15
    assert summary[key]["usd"] > 0
