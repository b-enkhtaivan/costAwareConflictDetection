"""Aggregate cost & latency per run from cost.jsonl files.

Reports total USD (re-estimated from tokens to fix any old missing-price rows),
LLM call count, total in/out tokens, mean/median wall_ms per call.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from bigdata2026.cost_logger import estimate_usd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs",
        nargs="*",
        default=[
            "wiki-base:runs/baseline_wikicontradict/cost.jsonl",
            "wiki-k10-base:runs/baseline_wikicontradict_k10/cost.jsonl",
            "wiki-cascade-openai4.1:runs/m5_wiki_cascade/cost.jsonl",
            "wiki-cascade-qwen32b:runs/m5_wiki_cascade_qwen32b/cost.jsonl",
            "contradoc-base:runs/baseline_contradoc/cost.jsonl",
            "contradoc-k20-base:runs/baseline_contradoc_k20/cost.jsonl",
            "contradoc-k20-cascade:runs/m5_contradoc_k20_cascade/cost.jsonl",
            "contradoc-k20-cascade-qwen32b:runs/m5_contradoc_k20_cascade_qwen32b/cost.jsonl",
            "vitaminc-sample-base:runs/baseline_vitaminc_sample/cost.jsonl",
            "vitaminc-full-base:runs/baseline_vitaminc_full/cost.jsonl",
            "downstream-qa-wiki:runs/downstream_qa_wiki/cost.jsonl",
            "downstream-qa-wiki-judge:runs/downstream_qa_wiki/cost_judge.jsonl",
            "downstream-qa-wiki-qwen32b:runs/downstream_qa_wiki_qwen32b/cost.jsonl",
            "downstream-qa-wiki-qwen32b-judge:runs/downstream_qa_wiki_qwen32b/cost_judge.jsonl",
            "conflicts-base:runs/baseline_conflicts/cost.jsonl",
            "downstream-qa-conflicts:runs/downstream_qa_conflicts/cost.jsonl",
            "downstream-qa-conflicts-judge:runs/downstream_qa_conflicts/cost_judge.jsonl",
        ],
    )
    ap.add_argument("--output", default="runs/cost_latency_table.md")
    args = ap.parse_args()

    lines = [
        "# Cost & latency per run\n",
        "| Run | Model | Calls | In tok | Out tok | USD (re-est) | Wall ms mean | Wall ms p50 | Wall ms p95 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for spec in args.runs:
        name, path = spec.split(":", 1)
        p = Path(path)
        if not p.exists():
            print(f"[warn] missing {path}")
            continue
        by_model: dict[str, dict] = {}
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            m = r["model"]
            agg = by_model.setdefault(m, {"calls": 0, "in": 0, "out": 0, "usd": 0.0, "wall": []})
            agg["calls"] += 1
            agg["in"] += int(r.get("in_tokens", 0))
            agg["out"] += int(r.get("out_tokens", 0))
            agg["usd"] += estimate_usd(m, int(r.get("in_tokens", 0)), int(r.get("out_tokens", 0)))
            agg["wall"].append(float(r.get("wall_ms", 0.0)))
        for model, a in by_model.items():
            w = sorted(a["wall"]) or [0.0]
            mean = statistics.mean(w)
            p50 = w[len(w) // 2]
            p95 = w[min(len(w) - 1, int(0.95 * len(w)))]
            lines.append(
                f"| {name} | {model} | {a['calls']} | {a['in']} | {a['out']} "
                f"| ${a['usd']:.3f} | {mean:.0f} | {p50:.0f} | {p95:.0f} |"
            )

    out_text = "\n".join(lines) + "\n"
    Path(args.output).write_text(out_text, encoding="utf-8")
    print(out_text)
    print(f"[cost] wrote {args.output}")


if __name__ == "__main__":
    main()
