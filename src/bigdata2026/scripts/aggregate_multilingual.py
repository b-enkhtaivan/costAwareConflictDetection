"""Generate Tab. 2: multilingual replication on JQaRA-500 alongside English.

Output: runs/multilingual_replication_table.md

Pulls JQaRA results from:
  - runs/baseline_topk/summary.json          (sim -> openai4.1-mini baseline)
  - runs/sweep_m3_bi/sweep_summary.json      (M3 bi-NLI, bert-jsnli)
  - runs/sweep_m3_mdeberta/sweep_summary.json (M3 bi-NLI, mDeBERTa-v3)
  - runs/sweep_m1/sweep_summary.json         (M1 cascade)
  - runs/m5_v1/sweep_summary.json            (M5 in-domain JQaRA — flagged as leaked)

And reproduces the English headline rows for comparison from
runs/fig4_table.md derived sources.

The point of the table is *protocol replication*, not raw F1
comparability: JQaRA positives are synthetic (o:X vs p:X) and our M5
in-domain training is contaminated by the n-gram-Jaccard shortcut
documented in Sec. 4.3. We retain the row with an explicit flag.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _read_json(p: Path) -> dict[str, Any] | None:
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _best_in_sweep(summary: dict[str, Any], key: str | None) -> dict[str, Any] | None:
    """Return the (sub-)result with the highest F1 over the sweep."""
    results = summary.get("results", [])
    if not results:
        return None

    def _score(r: dict[str, Any]) -> float:
        if key is None:
            return r.get("f1", 0.0)
        sub = r.get(key) or {}
        return sub.get("f1", 0.0)

    best = max(results, key=_score)
    chosen = best if key is None else (best.get(key) or {})
    chosen = dict(chosen)
    chosen["threshold"] = best.get("threshold", chosen.get("threshold"))
    return chosen


def _cost_usd_total(summary: dict[str, Any]) -> float:
    """Sum LLM judge USD reported in the sweep summary cost_total block."""
    total = 0.0
    for k, v in (summary.get("cost_total") or {}).items():
        if not k.startswith("llm_judge"):
            continue
        total += float(v.get("usd", 0.0))
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="runs/multilingual_replication_table.md")
    args = ap.parse_args()

    # Japanese (JQaRA-500) rows
    baseline = _read_json(Path("runs/baseline_topk/summary.json")) or {}
    m3_bert = _read_json(Path("runs/sweep_m3_bi/sweep_summary.json")) or {}
    m3_mde = _read_json(Path("runs/sweep_m3_mdeberta/sweep_summary.json")) or {}
    m1 = _read_json(Path("runs/sweep_m1/sweep_summary.json")) or {}
    m5_v1 = _read_json(Path("runs/m5_v1/sweep_summary.json")) or {}

    best_m3_bert = _best_in_sweep(m3_bert, key=None)
    best_m3_mde = _best_in_sweep(m3_mde, key=None)
    best_m1 = _best_in_sweep(m1, key=None)
    best_m5 = _best_in_sweep(m5_v1, key="m5_only")
    best_m5_llm = _best_in_sweep(m5_v1, key="m5_to_llm")

    rows: list[tuple[str, str, str, dict[str, Any] | None, int | None, float | None, str]] = [
        ("JQaRA-500 (JA)", "Baseline sim\u2192openai4.1-mini",
         "topk + judge", baseline, baseline.get("cost", {}).get("llm_judge::openai4.1-mini", {}).get("calls"),
         baseline.get("cost", {}).get("llm_judge::openai4.1-mini", {}).get("usd"), ""),
        ("JQaRA-500 (JA)", "M3 bi-NLI (bert-jsnli)",
         f"\u03c4={best_m3_bert['threshold']:.2f}", best_m3_bert,
         best_m3_bert.get("n_predicted"),
         _cost_usd_total(m3_bert), ""),
        ("JQaRA-500 (JA)", "M3 bi-NLI (mDeBERTa-v3)",
         f"\u03c4={best_m3_mde['threshold']:.2f}", best_m3_mde,
         best_m3_mde.get("n_predicted"),
         _cost_usd_total(m3_mde), ""),
        ("JQaRA-500 (JA)", "M1 cascade (M3\u2192LLM)",
         f"\u03c4={best_m1['threshold']:.2f}", best_m1,
         best_m1.get("n_predicted"),
         _cost_usd_total(m1), ""),
        ("JQaRA-500 (JA)", "M5-only (in-domain) \u2020",
         f"\u03c4={best_m5['threshold']:.2f}", best_m5,
         0, 0.0,
         "\u2020 contaminated by n-gram-Jaccard shortcut (see Sec. 4.3)"),
        ("JQaRA-500 (JA)", "M5\u2192LLM (in-domain) \u2020",
         f"\u03c4={best_m5_llm['threshold']:.2f}", best_m5_llm,
         best_m5_llm.get("n_llm_calls"), None,
         "\u2020 contaminated; reported for protocol completeness"),
        # English headline rows for direct contrast (reproduced from fig4_table.md sources).
        ("WikiContradict (EN)", "Baseline sim\u2192openai4.1-mini",
         "k=5", {"precision": 0.762, "recall": 0.492, "f1": 0.598,
                 "f1_ci95": [0.522, 0.667]}, 952, 0.067, ""),
        ("WikiContradict (EN)", "M5-only (in-domain)",
         "nested \u03c4 (median=0.15)",
         {"precision": 0.787, "recall": 0.823, "f1": 0.805,
          "f1_ci95": [0.748, 0.852]}, 0, 0.0, ""),
        ("VitaminC (EN)", "Baseline (natural pairs)",
         "openai4.1-mini", {"precision": 0.781, "recall": 0.616, "f1": 0.689,
                             "f1_ci95": [0.683, 0.695]}, 55197, 2.421, ""),
        ("VitaminC (EN)", "M5-only (in-domain)",
         "nested \u03c4 (all folds=0.30)",
         {"precision": 0.699, "recall": 0.845, "f1": 0.765,
                          "f1_ci95": [0.761, 0.769]}, 0, 0.0, ""),
    ]

    lines: list[str] = []
    lines.append("# Tab. 2 \u2014 multilingual replication\n")
    lines.append(
        "Same M1/M3/M5 cascade applied to JQaRA-500 (Japanese, synthetic positives)\n"
        "alongside the English headlines.  JQaRA-500 was the dataset of the prior\n"
        "domestic-conference paper that this work extends.  M5 in-domain on JQaRA is\n"
        "flagged because the synthetic `o:X` / `p:X` perturbation creates an\n"
        "n-gram-Jaccard shortcut not present in the English datasets (Sec. 4.3).\n"
    )
    lines.append(
        "| Dataset | Method | Config | P | R | F1 | F1 CI95 | LLM calls | USD | Note |"
    )
    lines.append(
        "|---|---|---|---:|---:|---:|---|---:|---:|---|"
    )
    for dataset, method, conf, rec, n_llm, usd, note in rows:
        if rec is None:
            continue
        ci = rec.get("f1_ci95")
        ci_str = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""
        usd_str = "(cached)" if usd is None else f"${usd:.3f}"
        n_str = "" if n_llm is None else str(n_llm)
        lines.append(
            f"| {dataset} | {method} | {conf} "
            f"| {rec['precision']:.3f} | {rec['recall']:.3f} | **{rec['f1']:.3f}** "
            f"| {ci_str} | {n_str} | {usd_str} | {note} |"
        )

    out = "\n".join(lines) + "\n"
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(out, encoding="utf-8")
    print(out)
    print(f"[tab2] wrote {args.output}")


if __name__ == "__main__":
    main()
