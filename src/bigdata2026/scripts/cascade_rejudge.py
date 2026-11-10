"""Re-judge M5-selected pairs with a stronger LLM and report cascade Pareto.

Reads M5 OOF predictions and the underlying dataset, runs LLMJudge on the
threshold-selected subset with checkpoint resilience, then computes the
M5->LLM(strong) detection scores at each tau. Output is a cascade summary
that complements ``runs/m5_<dataset>/sweep_summary.json``.

Default target = runs/m5_wiki/ with WikiContradict + gpt-4o.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from bigdata2026.cost_logger import CostLogger
from bigdata2026.metrics import bootstrap_f1_ci, detection_scores
from bigdata2026.runner import _load_dataset
from bigdata2026.schemas import ContradictionPair, RunConfig
from bigdata2026.stages.llm_judge import LLMConfig, LLMJudge


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline_wikicontradict.yaml")
    ap.add_argument("--oof", default="runs/m5_wiki/oof_predictions.jsonl")
    ap.add_argument("--output-dir", default="runs/m5_wiki_cascade")
    ap.add_argument("--judge-model", default="gpt-4o")
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument(
        "--thresholds",
        default="0.05,0.1,0.2,0.3,0.5,0.7,0.9",
    )
    ap.add_argument(
        "--vllm-base-url",
        default=None,
        help="If set, use VLLMChatClient against this OpenAI-compatible endpoint "
        "(e.g. http://localhost:8000/v1) instead of ChatClient.",
    )
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cost_logger = CostLogger(out_dir / "cost.jsonl")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = RunConfig(**yaml.safe_load(f))

    dataset = _load_dataset(cfg.dataset)
    records_by_id = {r.id: r for r in dataset.records}

    oof_rows = []
    for line in Path(args.oof).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        oof_rows.append(json.loads(line))

    thresholds = [float(t.strip()) for t in args.thresholds.split(",")]
    # Union of all selected pairs across thresholds (largest selection = lowest tau).
    tau_min = min(thresholds)
    selected_union = [
        (r["a"], r["b"]) for r in oof_rows if r["p_oof"] >= tau_min
    ]
    print(
        f"[cascade] {len(oof_rows)} candidates, union@tau>={tau_min}: "
        f"{len(selected_union)} pairs -> judge with {args.judge_model}"
    )

    custom_client = None
    if args.vllm_base_url is not None:
        from bigdata2026.vllm_client import VLLMChatClient

        custom_client = VLLMChatClient(
            model=args.judge_model,
            base_url=args.vllm_base_url,
        )
        print(f"[cascade] using vLLM endpoint {args.vllm_base_url} for {args.judge_model}")

    judge = LLMJudge(
        LLMConfig(
            model=args.judge_model,
            temperature=0.0,
            max_tokens=args.max_tokens,
        ),
        cost_logger=cost_logger,
        client=custom_client,
    )
    ckpt = out_dir / f"judge_{args.judge_model}.jsonl"
    yes_pairs = judge.judge_pairs(records_by_id, selected_union, checkpoint_path=ckpt)
    yes_set = {frozenset({a, b}) for a, b in yes_pairs}
    print(f"[cascade] yes_pairs = {len(yes_pairs)} / {len(selected_union)}")

    results = []
    for tau in thresholds:
        sel = [(r["a"], r["b"]) for r in oof_rows if r["p_oof"] >= tau]
        cascaded = [(a, b) for a, b in sel if frozenset({a, b}) in yes_set]
        pred = [
            ContradictionPair(id_a=a, id_b=b, source="m5_cascade") for a, b in cascaded
        ]
        s = detection_scores(pred, dataset.gold_pairs)
        lo, hi = bootstrap_f1_ci(pred, dataset.gold_pairs, seed=cfg.seed)
        results.append(
            {
                "threshold": tau,
                "n_selected_m5": len(sel),
                "n_llm_calls": len(sel),
                "n_predicted": len(cascaded),
                "precision": s.precision,
                "recall": s.recall,
                "f1": s.f1,
                "f1_ci95": [lo, hi],
            }
        )
        print(
            f"  tau={tau:.2f}  m5_selected={len(sel):4d}  "
            f"llm_yes={len(cascaded):4d}  "
            f"P={s.precision:.3f} R={s.recall:.3f} F1={s.f1:.3f}"
        )

    summary = {
        "config": args.config,
        "oof": args.oof,
        "judge_model": args.judge_model,
        "n_candidates": len(oof_rows),
        "n_union_judged": len(selected_union),
        "thresholds": thresholds,
        "results": results,
    }
    (out_dir / "cascade_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[cascade] wrote {out_dir / 'cascade_summary.json'}")


if __name__ == "__main__":
    main()
