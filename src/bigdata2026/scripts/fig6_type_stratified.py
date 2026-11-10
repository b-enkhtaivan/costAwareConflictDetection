"""Fig.6 — contradiction-type stratified F1 on VitaminC.

Heuristic type classifier (regex over the claim text):
  - numeric  : contains digits or unit/quantity keywords
  - temporal : contains a year (1500-2099), a month name, or temporal keywords
  - negation : contains a negation cue
  - other    : default bucket for everything else (often entity-related)

A pair may be assigned to the *most specific* of these (priority: temporal >
numeric > negation > other). The classifier is intentionally simple; we
report it as a heuristic stratification, not as a learned typology.

For each type T we compute pairwise P/R/F1 on the subset where the claim has
type T, using:
  - M5-only at tau=0.30 (the headline operating point from sweep_summary.json)
  - Baseline = openai4.1-mini (yes/no) from the cached judge file
  - M3 bi-NLI at tau=0.30 (max(fwd, rev) on (claim sent x evidence sent))

Output:
  - runs/fig6_type_stratified/per_type.json (raw counts + P/R/F1)
  - runs/fig6_type_stratified/table.md      (markdown)
  - runs/figures/fig6_per_type.{png,pdf}    (grouped bar chart)
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt


MONTHS = (
    "january february march april may june july august september october "
    "november december"
).split()
TEMPORAL_CUES = MONTHS + [
    "yesterday", "tomorrow", "century", "decade", "year", "month", "week",
    "before", "after", "since", "until", "during", "previously",
    "currently", "recently", "later", "earlier", "ago",
]
NUMERIC_UNITS = [
    "million", "billion", "thousand", "trillion", "percent",
    "kg", "km", "miles", "meters", "metres", "feet", "inches",
    "dollars", "yen", "pounds", "euros", "usd",
]
NEGATION_CUES = [
    " not ", " never ", " no ", "n't", " none ", " neither ", " nor ",
    " without ", " fails to ", " unable to ", " cannot ", " can't ",
]
YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20\d{2})\b")
DIGIT_RE = re.compile(r"\d")


def classify(claim: str) -> str:
    c = " " + claim.lower() + " "
    has_year = bool(YEAR_RE.search(claim))
    has_month = any(f" {m} " in c for m in MONTHS)
    has_temporal_cue = any(f" {w} " in c for w in TEMPORAL_CUES)
    if has_year or has_month or has_temporal_cue:
        return "temporal"
    has_unit = any(f" {u} " in c or f" {u}." in c for u in NUMERIC_UNITS)
    if has_unit or DIGIT_RE.search(claim):
        return "numeric"
    if any(cue in c for cue in NEGATION_CUES):
        return "negation"
    return "other"


def _load_jsonl(p: Path) -> list[dict[str, Any]]:
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


def _pair_key(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((a, b)))  # type: ignore[return-value]


def _load_nli_features(p: Path) -> dict[tuple[str, str], dict[str, float]]:
    """Return key -> features dict if present."""
    out: dict[tuple[str, str], dict[str, float]] = {}
    if not p.exists():
        return out
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            a = rec.get("a") or rec.get("id_a")
            b = rec.get("b") or rec.get("id_b")
            if a is None or b is None:
                continue
            out[_pair_key(a, b)] = rec
    return out


def _load_judge_cache(p: Path) -> dict[tuple[str, str], int]:
    """Return key -> 1 if LLM said yes else 0."""
    out: dict[tuple[str, str], int] = {}
    if not p.exists():
        return out
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            a = rec.get("a") or rec.get("id_a")
            b = rec.get("b") or rec.get("id_b")
            if a is None or b is None:
                continue
            # baseline format: {"yes": true/false}; resilient to other shapes.
            if "yes" in rec:
                yes = 1 if rec["yes"] else 0
            else:
                label = rec.get("label") or rec.get("decision")
                if label is None:
                    continue
                yes = 1 if str(label).lower() in {"yes", "true", "1"} else 0
            out[_pair_key(a, b)] = yes
    return out


def _scores(gold: set, pred: set) -> tuple[float, float, float, int, int, int]:
    tp = len(gold & pred)
    fp = len(pred - gold)
    fn = len(gold - pred)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1, tp, fp, fn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vitaminc", default="data/vitaminc.jsonl")
    ap.add_argument("--m5-oof", default="runs/m5_vitaminc/oof_predictions.jsonl")
    ap.add_argument("--m5-tau", type=float, default=0.30)
    ap.add_argument("--judge", default="runs/baseline_vitaminc_full/judge_openai4.1-mini.jsonl")
    ap.add_argument("--nli-features",
                    default="runs/m5_nli_features_vitaminc/nli_features.jsonl")
    ap.add_argument("--m3-tau", type=float, default=0.30)
    ap.add_argument("--out-dir", default="runs/fig6_type_stratified")
    ap.add_argument("--fig-dir", default="runs/figures")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    vc_rows = _load_jsonl(Path(args.vitaminc))
    print(f"[fig6] loaded {len(vc_rows)} VitaminC rows")

    # Build pair universe and gold.
    pair_type: dict[tuple[str, str], str] = {}
    gold: set[tuple[str, str]] = set()
    universe: set[tuple[str, str]] = set()
    for row in vc_rows:
        rid = row["id"]
        a, b = f"c:{rid}", f"e:{rid}"
        key = _pair_key(a, b)
        pair_type[key] = classify(row.get("claim", ""))
        universe.add(key)
        if row.get("label") == "REFUTES":
            gold.add(key)

    type_counts = Counter(pair_type[k] for k in universe)
    type_counts_gold = Counter(pair_type[k] for k in gold)
    print(f"[fig6] type counts (universe): {dict(type_counts)}")
    print(f"[fig6] type counts (gold):     {dict(type_counts_gold)}")

    # M5 predictions at the headline operating point.
    m5_pred: set[tuple[str, str]] = set()
    with open(args.m5_oof, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if float(rec.get("p_oof", 0.0)) >= args.m5_tau:
                m5_pred.add(_pair_key(rec["a"], rec["b"]))

    # Baseline (openai4.1-mini) predictions.
    judge = _load_judge_cache(Path(args.judge))
    baseline_pred = {k for k, v in judge.items() if v == 1}

    # M3 bi-NLI (max(fwd, rev)) predictions.
    nli = _load_nli_features(Path(args.nli_features))
    m3_pred: set[tuple[str, str]] = set()
    for k, rec in nli.items():
        fwd = float(
            rec.get("nli_fwd_max",
                    (rec.get("fwd") or {}).get("max",
                                                 rec.get("max_fwd", 0.0)))
        )
        rev = float(
            rec.get("nli_rev_max",
                    (rec.get("rev") or {}).get("max",
                                                 rec.get("max_rev", 0.0)))
        )
        if max(fwd, rev) >= args.m3_tau:
            m3_pred.add(k)

    print(f"[fig6] |m5_pred|={len(m5_pred)} |baseline_pred|={len(baseline_pred)} "
          f"|m3_pred|={len(m3_pred)}")

    # Per-type F1 stratification.
    results = {}
    overall = {}
    methods = {
        "Learned filter": m5_pred,
        "Baseline (GPT-4.1 mini)": baseline_pred,
        "Bidirectional NLI": m3_pred,
    }
    for tname, pred in methods.items():
        overall[tname] = dict(zip(
            ("precision", "recall", "f1", "tp", "fp", "fn"),
            _scores(gold, pred),
        ))
        per_type = {}
        for t in ("temporal", "numeric", "negation", "other"):
            gold_t = {k for k in gold if pair_type.get(k) == t}
            pred_t = {k for k in pred if pair_type.get(k) == t}
            per_type[t] = dict(zip(
                ("precision", "recall", "f1", "tp", "fp", "fn"),
                _scores(gold_t, pred_t),
            ))
            per_type[t]["n_gold"] = len(gold_t)
            per_type[t]["n_pred"] = len(pred_t)
        results[tname] = per_type

    out_json = {
        "params": {"m5_tau": args.m5_tau, "m3_tau": args.m3_tau,
                    "judge_model": "openai4.1-mini"},
        "type_counts_universe": dict(type_counts),
        "type_counts_gold": dict(type_counts_gold),
        "overall": overall,
        "per_type": results,
    }
    (out_dir / "per_type.json").write_text(
        json.dumps(out_json, indent=2), encoding="utf-8")

    # Markdown table.
    types = ["temporal", "numeric", "negation", "other"]
    lines = []
    lines.append("# Fig. 6 \u2014 contradiction-type stratified F1 on VitaminC\n")
    lines.append(
        "Heuristic claim-text classifier (temporal > numeric > negation > other).\n"
        f"Gold positives per type: " +
        ", ".join(f"{t}={type_counts_gold.get(t, 0)}" for t in types) + ".\n"
    )
    lines.append(
        "| Type | n gold | Method | P | R | F1 | n pred |"
    )
    lines.append("|---|---:|---|---:|---:|---:|---:|")
    for t in types:
        n_gold = type_counts_gold.get(t, 0)
        for method, per_type in results.items():
            r = per_type[t]
            lines.append(
                f"| {t} | {n_gold} | {method} "
                f"| {r['precision']:.3f} | {r['recall']:.3f} | **{r['f1']:.3f}** "
                f"| {r['n_pred']} |"
            )
    (out_dir / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Grouped bar chart.
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    method_order = ["Learned filter", "Baseline (GPT-4.1 mini)", "Bidirectional NLI"]
    colors = {"Learned filter": "#1f77b4", "Baseline (GPT-4.1 mini)": "#7f7f7f",
              "Bidirectional NLI": "#ff7f0e"}
    x = list(range(len(types)))
    w = 0.27
    for i, method in enumerate(method_order):
        f1s = [results[method][t]["f1"] for t in types]
        offset = (i - 1) * w
        bars = ax.bar([xi + offset for xi in x], f1s, width=w,
                      color=colors[method], edgecolor="black", label=method)
        for rect, v in zip(bars, f1s):
            ax.annotate(f"{v:.2f}",
                        xy=(rect.get_x() + rect.get_width() / 2, v),
                        xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=10, color="black")
    ax.set_xticks(x)
    ax.set_xticklabels([
        f"{t}\n(n={type_counts_gold.get(t, 0)})" for t in types
    ])
    ax.set_ylabel("F1", fontsize=12, color="black")
    ax.tick_params(axis="both", labelsize=12, labelcolor="black")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=11, labelcolor="black")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig6_per_type.{ext}", dpi=150,
                    bbox_inches="tight")
    print(f"[fig6] wrote {fig_dir / 'fig6_per_type.png'} + {out_dir / 'table.md'}")


if __name__ == "__main__":
    main()
