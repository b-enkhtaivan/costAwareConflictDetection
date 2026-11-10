"""Render Fig.1: M3 (bi-NLI) threshold Pareto across datasets and NLI models.

Combines:
  - JQaRA-500 + bert-jsnli  (runs/sweep_m3_bi/sweep_summary.json)
  - JQaRA-500 + mDeBERTa-v3 (runs/sweep_m3_mdeberta/sweep_summary.json)
  - Wiki / ContraDoc / VitaminC bi-NLI (runs/m3_ablation/{wiki,contradoc,vitaminc}_summary.json)

Annotates the unidirectional single-point result reported by the domestic
paper (F1=0.580 at tau=0.7) for comparison.  The local replication contains
495 records after conversion and is labelled accordingly.

Output: runs/figures/fig1_m3_pareto.{png,pdf}.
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


def _extract_pareto(summary: dict[str, Any]) -> tuple[list[float], list[float]]:
    """Return (thresholds, F1s) sorted by threshold."""
    pts = []
    for r in summary["results"]:
        f1 = (r.get("m5_only") or r).get("f1", r.get("f1", 0.0))
        pts.append((r["threshold"], f1))
    pts.sort()
    return [p[0] for p in pts], [p[1] for p in pts]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="runs/figures")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # (label, path, color, marker, linestyle)
    series = [
        ("JQaRA-derived (495) + bert-jsnli (bi)",
         "runs/sweep_m3_bi/sweep_summary.json",
         "#d62728", "o", "-"),
        ("JQaRA-derived (495) + mDeBERTa-v3 (bi)",
         "runs/sweep_m3_mdeberta/sweep_summary.json",
         "#9467bd", "D", "-"),
        ("WikiContradict (bi-NLI)",
         "runs/m3_ablation/wiki_summary.json",
         "#1f77b4", "s", "--"),
        ("ContraDoc (bi-NLI)",
         "runs/m3_ablation/contradoc_summary.json",
         "#2ca02c", "^", "--"),
        ("VitaminC (bi-NLI)",
         "runs/m3_ablation/vitaminc_summary.json",
         "#ff7f0e", "v", "--"),
    ]

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for label, path, color, marker, ls in series:
        s = _read_json(Path(path))
        if s is None:
            print(f"[warn] missing {path}")
            continue
        xs, ys = _extract_pareto(s)
        ax.plot(xs, ys, marker=marker, linestyle=ls, linewidth=1.7,
                color=color, label=label, markersize=6)

    # Unidirectional baseline single point (Japanese-domestic paper).
    ax.axhline(y=0.580, color="#888", linestyle=":", linewidth=1.2,
               label=r"JQaRA uni-NLI (prior work, single $\tau$=0.7)")
    ax.scatter([0.7], [0.580], color="#888", marker="x", s=80, zorder=5)

    ax.set_xlabel(r"NLI contradiction threshold $\tau$", fontsize=12,
                  color="black")
    ax.set_ylabel("F1", fontsize=12, color="black")
    ax.set_xlim(0.05, 1.0)
    ax.set_ylim(0.0, 0.9)
    ax.grid(True, linestyle=":", alpha=0.5)
    # Place the legend in the empty middle-left band, with its top near F1=0.55.
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.62), fontsize=9.5,
              ncol=1, framealpha=0.92, labelcolor="black", labelspacing=0.18,
              borderpad=0.25, handletextpad=0.6)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1_m3_pareto.{ext}", dpi=150,
                    bbox_inches="tight")
    print(f"[fig1] wrote {out_dir / 'fig1_m3_pareto.png'} and .pdf")


if __name__ == "__main__":
    main()
