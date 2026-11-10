"""Sample-baseline LLM judge on VitaminC for Fig.4 completeness.

VitaminC's natural pairing is (claim, evidence) with SUPPORTS/REFUTES/NEI
labels. We treat REFUTES as positive (contradiction). A random subsample is
judged with openai4.1-mini directly (no retrieval — pairs are already given).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from bigdata2026.schemas import ContradictionPair, Record
from bigdata2026.stages.llm_judge import LLMConfig, LLMJudge
from bigdata2026.metrics import bootstrap_f1_ci, detection_scores
from bigdata2026.cost_logger import CostLogger


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/vitaminc.jsonl")
    ap.add_argument("--output-dir", default="runs/baseline_vitaminc_sample")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="openai4.1-mini")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    rows = rows[: args.n]
    print(f"[vc-base] sampled {len(rows)} / total")

    records_by_id: dict[str, Record] = {}
    pairs: list[tuple[str, str]] = []
    gold_pairs: list[ContradictionPair] = []
    for o in rows:
        uid = str(o["id"])
        cid, eid = f"c:{uid}", f"e:{uid}"
        records_by_id[cid] = Record(id=cid, text=o["claim"])
        records_by_id[eid] = Record(id=eid, text=o["evidence"])
        pairs.append((cid, eid))
        if str(o.get("label", "")).upper() == "REFUTES":
            gold_pairs.append(ContradictionPair(id_a=cid, id_b=eid))
    print(f"[vc-base] gold REFUTES = {len(gold_pairs)} / {len(pairs)}")

    cost_logger = CostLogger(out_dir / "cost.jsonl")
    judge = LLMJudge(LLMConfig(model=args.model), cost_logger=cost_logger)
    ckpt = out_dir / f"judge_{args.model}.jsonl"
    positives = judge.judge_pairs(records_by_id, pairs, checkpoint_path=ckpt)
    pred_pairs = [ContradictionPair(id_a=a, id_b=b) for a, b in positives]
    det = detection_scores(pred_pairs, gold_pairs)
    lo, hi = bootstrap_f1_ci(pred_pairs, gold_pairs, n_resamples=1000, seed=0)
    summary = {
        "n_sample": len(pairs),
        "n_gold": len(gold_pairs),
        "model": args.model,
        "precision": det.precision,
        "recall": det.recall,
        "f1": det.f1,
        "f1_ci95": [lo, hi],
        "n_llm_calls": len(pairs),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
