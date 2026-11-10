"""Render Fig.4 / Table 1 as a grouped bar chart (F1 + $) per dataset.

Reads the same sweep_summary.json / baseline summaries used by aggregate_fig4
and writes a PNG + PDF to runs/figures/fig4_pareto.{png,pdf}.

Each dataset gets a triplet of bars:
  - baseline sim->LLM F1
  - M5-only F1
  - M5 -> cascade F1 (if available)
plus a dollar annotation showing baseline USD vs M5 $0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt


def _read_json(p: Path) -> dict[str, Any] | None:
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _read_cost_total(p: Path) -> float:
    if not p.exists():
        return 0.0
    total = 0.0
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        total += float(rec.get("usd", rec.get("cost_usd", 0.0)))
    return total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="runs/figures")
    args = ap.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # (label, m5_summary_path, baseline_cost_path, override_baseline_summary)
    specs = [
        ("Wiki k=5", "runs/m5_wiki/sweep_summary.json",
         "runs/baseline_wikicontradict/cost.jsonl", None),
        ("Wiki k=10", "runs/m5_wiki_k10/sweep_summary.json",
         "runs/baseline_wikicontradict_k10/cost.jsonl",
         "runs/baseline_wikicontradict_k10/summary.json"),
        ("ContraDoc k=5", "runs/m5_contradoc/sweep_summary.json",
         "runs/baseline_contradoc/cost.jsonl", None),
        ("ContraDoc k=20", "runs/m5_contradoc_k20/sweep_summary.json",
         "runs/baseline_contradoc_k20/cost.jsonl",
         "runs/baseline_contradoc_k20/summary.json"),
        ("VitaminC", "runs/m5_vitaminc/sweep_summary.json",
         "runs/baseline_vitaminc_full/cost.jsonl",
         "runs/baseline_vitaminc_full/summary.json"),
    ]

    labels = []
    baseline_f1 = []
    m5_f1 = []
    baseline_usd = []
    for label, m5_path, cost_path, override in specs:
        m5 = _read_json(Path(m5_path))
        if m5 is None:
            print(f"[warn] missing {m5_path}")
            continue
        baseline = m5.get("baseline_sim_to_llm") or {}
        if override:
            ov = _read_json(Path(override))
            if ov:
                baseline = {"f1": ov["f1"], "precision": ov["precision"],
                            "recall": ov["recall"]}
        # Top-k datasets use endpoint-disjoint nested CV; naturally paired
        # VitaminC uses nested GroupKFold.
        if m5.get("endpoint_disjoint_cv"):
            best_m5 = float(m5["endpoint_disjoint_cv"]["m5_only"]["f1"])
        elif m5.get("nested_cv"):
            best_m5 = float(m5["nested_cv"]["m5_only"]["f1"])
        else:
            raise ValueError(
                f"{m5_path}: missing nested_cv; run recompute_nested_m5 first"
            )
        labels.append(label)
        baseline_f1.append(baseline.get("f1", 0.0))
        m5_f1.append(best_m5 or 0.0)
        baseline_usd.append(_read_cost_total(Path(cost_path)) if cost_path else 0.0)

    # Plot
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = list(range(len(labels)))
    w = 0.38
    bars_b = ax.bar([xi - w / 2 for xi in x], baseline_f1, width=w,
                    color="#bdbdbd", edgecolor="black",
                    label="Per-pair GPT-4.1 mini")
    bars_m = ax.bar([xi + w / 2 for xi in x], m5_f1, width=w,
                    color="#1f77b4", edgecolor="black",
                    label="Learned filter (nested CV, 0 API calls)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12, color="black")
    ax.set_ylabel("F1", fontsize=14, color="black")
    ax.tick_params(axis="y", labelsize=12, labelcolor="black")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=11, labelcolor="black")
    # Annotate baseline USD on top of baseline bars; "0 API" on M5 bars.
    for bi, (rect, usd) in enumerate(zip(bars_b, baseline_usd)):
        h = rect.get_height()
        ax.annotate(f"\\${usd:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9.5, color="#444")
    for rect in bars_m:
        h = rect.get_height()
        ax.annotate("0 API", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9.5, color="#1f4f8a",
                    fontweight="bold")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig4_pareto.{ext}", dpi=150,
                    bbox_inches="tight")
    print(f"[fig4] wrote {out_dir / 'fig4_pareto.png'} and .pdf")


if __name__ == "__main__":
    main()
