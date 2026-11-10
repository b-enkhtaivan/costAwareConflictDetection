"""Fig.5 — scaling of M5-only vs sim->LLM baseline on VitaminC.

Subsamples the 55 197 VitaminC natural (claim, evidence) pairs at multiple
sizes and reports detection F1 and cost for:

  - baseline : openai4.1-mini judge on every sampled pair (from the cached
    full baseline judge JSONL)
  - M5-only  : threshold over the in-domain LightGBM OOF predictions

No new LLM calls are made; this script only re-aggregates the existing
caches (``runs/baseline_vitaminc_full/judge_openai4.1-mini.jsonl`` and
``runs/m5_vitaminc/oof_predictions.jsonl``).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from bigdata2026.cost_logger import estimate_usd
from bigdata2026.metrics import bootstrap_f1_ci, detection_scores
from bigdata2026.schemas import ContradictionPair


def _load_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def _load_judge_cache(path: Path) -> dict[frozenset[str], bool]:
    cache: dict[frozenset[str], bool] = {}
    for rec in _load_jsonl(path):
        if rec.get("a") is None or rec.get("b") is None:
            continue
        if rec.get("error"):
            cache[frozenset({rec["a"], rec["b"]})] = False
        else:
            cache[frozenset({rec["a"], rec["b"]})] = bool(rec.get("yes", False))
    return cache


def _load_cost_per_call(path: Path) -> tuple[float, str]:
    """Mean USD per LLM call from a cost.jsonl, with the model name."""
    rows = _load_jsonl(path)
    if not rows:
        return 0.0, "?"
    total_in = sum(int(r.get("in_tokens", 0)) for r in rows)
    total_out = sum(int(r.get("out_tokens", 0)) for r in rows)
    model = rows[0].get("model", "?")
    total_usd = (
        sum(float(r.get("usd", 0.0)) for r in rows)
        or estimate_usd(model, total_in, total_out)
    )
    return total_usd / len(rows), model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/vitaminc.jsonl")
    ap.add_argument(
        "--m5-oof",
        default="runs/m5_vitaminc/oof_predictions.jsonl",
    )
    ap.add_argument(
        "--baseline-judge",
        default="runs/baseline_vitaminc_full/judge_openai4.1-mini.jsonl",
    )
    ap.add_argument(
        "--baseline-cost",
        default="runs/baseline_vitaminc_full/cost.jsonl",
    )
    ap.add_argument(
        "--sizes",
        default="1000,5000,10000,25000,55197",
    )
    ap.add_argument(
        "--m5-tau",
        type=float,
        default=0.30,
        help="Threshold from runs/m5_vitaminc/sweep_summary.json best F1.",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", default="runs/fig5_scaling")
    ap.add_argument("--table", default="runs/fig5_table.md")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load VitaminC rows in deterministic order; gold = REFUTES.
    rows: list[dict[str, Any]] = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    print(f"[fig5] loaded {len(rows)} VitaminC rows")

    # Build pair -> (label, m5_score, judge_yes) maps.
    m5_scores: dict[frozenset[str], float] = {}
    for r in _load_jsonl(Path(args.m5_oof)):
        m5_scores[frozenset({r["a"], r["b"]})] = float(r.get("p_oof", 0.0))
    print(f"[fig5] {len(m5_scores)} M5 OOF predictions")

    judge_cache = _load_judge_cache(Path(args.baseline_judge))
    print(f"[fig5] {len(judge_cache)} baseline judge entries")
    cost_per_call, judge_model = _load_cost_per_call(Path(args.baseline_cost))
    print(
        f"[fig5] baseline judge: {judge_model}, mean ${cost_per_call:.5f}/call"
    )

    pairs_all: list[dict[str, Any]] = []
    for r in rows:
        cid, eid = f"c:{r['id']}", f"e:{r['id']}"
        key = frozenset({cid, eid})
        if key not in m5_scores:
            continue
        pairs_all.append(
            {
                "id_a": cid,
                "id_b": eid,
                "label": 1 if str(r.get("label", "")).upper() == "REFUTES" else 0,
                "m5_score": m5_scores[key],
                "judge_yes": judge_cache.get(key, None),
            }
        )
    print(f"[fig5] {len(pairs_all)} usable pairs after intersection")
    if not pairs_all:
        raise SystemExit("no overlap between vitaminc rows and m5 OOF cache")

    rng = random.Random(args.seed)
    shuffled = pairs_all.copy()
    rng.shuffle(shuffled)

    sizes = [int(s) for s in args.sizes.split(",")]
    sizes = [s for s in sizes if s <= len(shuffled)]

    fig5: list[dict[str, Any]] = []
    for n in sizes:
        subset = shuffled[:n]
        gold = [
            ContradictionPair(id_a=p["id_a"], id_b=p["id_b"])
            for p in subset
            if p["label"] == 1
        ]
        # M5-only at fixed tau.
        m5_pred = [
            ContradictionPair(id_a=p["id_a"], id_b=p["id_b"])
            for p in subset
            if p["m5_score"] >= args.m5_tau
        ]
        m5_det = detection_scores(m5_pred, gold)
        m5_lo, m5_hi = bootstrap_f1_ci(m5_pred, gold, n_resamples=500, seed=args.seed)
        # Baseline using cached judge (treat missing as no LLM evaluation
        # available; skip from baseline N and report coverage).
        base_pred = [
            ContradictionPair(id_a=p["id_a"], id_b=p["id_b"])
            for p in subset
            if p["judge_yes"] is True
        ]
        n_judged = sum(1 for p in subset if p["judge_yes"] is not None)
        base_det = detection_scores(base_pred, gold)
        base_lo, base_hi = bootstrap_f1_ci(base_pred, gold, n_resamples=500, seed=args.seed)
        base_usd = n_judged * cost_per_call
        row = {
            "n": n,
            "n_gold": len(gold),
            "n_judged_in_cache": n_judged,
            "m5": {
                "tau": args.m5_tau,
                "n_pred": len(m5_pred),
                "precision": m5_det.precision,
                "recall": m5_det.recall,
                "f1": m5_det.f1,
                "f1_ci95": [m5_lo, m5_hi],
                "n_llm_calls": 0,
                "usd": 0.0,
            },
            "baseline": {
                "model": judge_model,
                "n_pred": len(base_pred),
                "precision": base_det.precision,
                "recall": base_det.recall,
                "f1": base_det.f1,
                "f1_ci95": [base_lo, base_hi],
                "n_llm_calls": n_judged,
                "usd": base_usd,
            },
        }
        fig5.append(row)
        print(
            f"  n={n:6d}  gold={len(gold):5d}  "
            f"M5 F1={m5_det.f1:.3f}  "
            f"baseline F1={base_det.f1:.3f} ({n_judged} calls, ${base_usd:.3f})"
        )

    (out_dir / "scaling.json").write_text(
        json.dumps(
            {
                "input": args.input,
                "m5_tau": args.m5_tau,
                "judge_model": judge_model,
                "cost_per_call_usd": cost_per_call,
                "sizes": sizes,
                "rows": fig5,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    md = [
        "# Fig.5 — Scaling of M5-only vs sim→LLM baseline on VitaminC",
        "",
        f"Subsampled from {len(shuffled)} natural (claim, evidence) pairs "
        f"with seed={args.seed}. Baseline judge = `{judge_model}` cached "
        f"from `{Path(args.baseline_judge).parent}`.",
        "",
        "| N | gold (REFUTES) | M5-only F1 | M5 CI95 | Baseline F1 | Baseline CI95 | LLM calls | USD |",
        "|---:|---:|---:|---|---:|---|---:|---:|",
    ]
    for r in fig5:
        md.append(
            f"| {r['n']} | {r['n_gold']} | "
            f"{r['m5']['f1']:.3f} | "
            f"[{r['m5']['f1_ci95'][0]:.3f}, {r['m5']['f1_ci95'][1]:.3f}] | "
            f"{r['baseline']['f1']:.3f} | "
            f"[{r['baseline']['f1_ci95'][0]:.3f}, {r['baseline']['f1_ci95'][1]:.3f}] | "
            f"{r['baseline']['n_llm_calls']} | ${r['baseline']['usd']:.3f} |"
        )
    Path(args.table).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[fig5] wrote {out_dir / 'scaling.json'} and {args.table}")


if __name__ == "__main__":
    main()
