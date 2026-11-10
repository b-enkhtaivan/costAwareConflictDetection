"""Render Fig.5: scaling curve of M5-only vs LLM baseline as N grows.

Reads runs/fig5_scaling/scaling.json and writes runs/figures/fig5_scaling.{png,pdf}.

Two-panel plot:
  (left)  F1 vs N (log-x), with bootstrap CI shading.
  (right) USD vs N (log-log) for the LLM baseline; M5 at $0 shown as a flat line.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="runs/fig5_scaling/scaling.json")
    ap.add_argument("--output-dir", default="runs/figures")
    args = ap.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    rows = data["rows"]
    ns = [r["n"] for r in rows]
    m5_f1 = [r["m5"]["f1"] for r in rows]
    m5_ci_lo = [r["m5"]["f1_ci95"][0] for r in rows]
    m5_ci_hi = [r["m5"]["f1_ci95"][1] for r in rows]
    base_f1 = [r["baseline"]["f1"] for r in rows]
    base_ci_lo = [r["baseline"]["f1_ci95"][0] for r in rows]
    base_ci_hi = [r["baseline"]["f1_ci95"][1] for r in rows]
    base_usd = [r["baseline"]["usd"] for r in rows]
    judge_model_display = {
        "openai4.1": "GPT-4.1",
        "openai4.1-mini": "GPT-4.1 mini",
    }.get(data["judge_model"], data["judge_model"])

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.2))

    ax1.plot(ns, m5_f1, marker="o", color="#1f77b4",
             linewidth=2, label="Learned filter ($0 API)")
    ax1.fill_between(ns, m5_ci_lo, m5_ci_hi, color="#1f77b4", alpha=0.18)
    ax1.plot(ns, base_f1, marker="s", color="#7f7f7f",
             linewidth=2, label=f"Baseline {judge_model_display}")
    ax1.fill_between(ns, base_ci_lo, base_ci_hi, color="#7f7f7f", alpha=0.18)
    ax1.set_xscale("log")
    ax1.set_xlabel("N (pairs evaluated)", fontsize=16, color="black")
    ax1.set_ylabel("F1", fontsize=16, color="black")
    ax1.set_title("F1 vs N (VitaminC subsampled)", fontsize=13, color="black")
    ax1.set_ylim(0.55, 0.85)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.tick_params(axis="both", labelsize=12, labelcolor="black")
    ax1.legend(loc="lower left", fontsize=11, labelcolor="black")

    ax2.plot(ns, base_usd, marker="s", color="#7f7f7f",
             linewidth=2, label="Baseline USD")
    ax2.plot(ns, [1e-3] * len(ns), marker="o", color="#1f77b4",
             linewidth=2, linestyle="--", label="Learned filter ($0 API)")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("N (pairs evaluated)", fontsize=16, color="black")
    ax2.set_ylabel("USD (log)", fontsize=16, color="black")
    ax2.set_title("USD vs N", fontsize=13, color="black")
    ax2.grid(True, which="both", linestyle=":", alpha=0.5)
    ax2.tick_params(axis="both", labelsize=12, labelcolor="black")
    ax2.legend(loc="lower left", bbox_to_anchor=(0.02, 0.08),
               fontsize=11, labelcolor="black")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig5_scaling.{ext}", dpi=150,
                    bbox_inches="tight")
    print(f"[fig5] wrote {out_dir / 'fig5_scaling.png'} and .pdf")


if __name__ == "__main__":
    main()
