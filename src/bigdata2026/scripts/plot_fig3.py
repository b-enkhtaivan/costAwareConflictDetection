"""Fig.3: LLM cascade Pareto extension.

For each dataset we compare three operating points:
  - Baseline (LLM judge on every Top-k pair, openai4.1-mini)
  - M5-only (LightGBM filter, no LLM)
  - M5 -> openai4.1 cascade (M5 selection then re-judge with the stronger LLM)

For M5-only we use nested-CV held-out F1; for the cascade we retain the
Pareto-sweep maximum, and for the baseline the single measured point.  We plot
(USD spent, F1) to show the cost--quality trade-off.

Inputs:
  Wiki k=5:
    baseline   runs/baseline_wikicontradict/summary.json + cost.jsonl
    M5-only    runs/m5_wiki/sweep_summary.json
    cascade    runs/m5_wiki_cascade/cascade_summary.json + cost.jsonl
  ContraDoc k=20:
    baseline   runs/baseline_contradoc_k20/summary.json + cost.jsonl
    M5-only    runs/m5_contradoc_k20/sweep_summary.json
    cascade    runs/m5_contradoc_k20_cascade/cascade_summary.json + cost.jsonl

Output: runs/figures/fig3_cascade.{png,pdf}, runs/fig3_table.md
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


def _sum_cost(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0.0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            continue
        total += float(o.get("usd", o.get("cost_usd", 0.0)))
    return total


def _best_m5only(sweep_path: Path) -> tuple[float, tuple[float, float], str]:
    d = json.loads(sweep_path.read_text(encoding="utf-8"))
    if d.get("endpoint_disjoint_cv"):
        endpoint = d["endpoint_disjoint_cv"]
        m = endpoint["m5_only"]
        low, high = endpoint["threshold_range"]
        return (
            m["f1"],
            tuple(m.get("f1_ci95", [m["f1"], m["f1"]])),
            f"endpoint-disjoint nested tau={low:g}--{high:g}",
        )
    if d.get("nested_cv"):
        nested = d["nested_cv"]
        m = nested["m5_only"]
        thresholds = "/".join(f"{value:g}" for value in nested["fold_thresholds"])
        return (
            m["f1"],
            tuple(m.get("f1_ci95", [m["f1"], m["f1"]])),
            f"nested τ={thresholds}",
        )
    raise ValueError(
        f"{sweep_path}: missing endpoint_disjoint_cv; run "
        "recompute_endpoint_disjoint_m5 first"
    )


def _best_cascade(path: Path) -> tuple[float, tuple[float, float], int]:
    d = json.loads(path.read_text(encoding="utf-8"))
    b = max(d["results"], key=lambda r: r["f1"])
    return b["f1"], tuple(b.get("f1_ci95", [b["f1"], b["f1"]])), int(b["n_llm_calls"])


def _baseline_f1_ci(summary_path: Path) -> tuple[float, tuple[float, float], int]:
    d = json.loads(summary_path.read_text(encoding="utf-8"))
    f1 = float(d["f1"])
    ci = tuple(d.get("f1_ci95", [f1, f1]))
    # Real LLM call count lives under cost.llm_judge::<model>.calls
    calls = 0
    for k, v in d.get("cost", {}).items():
        if k.startswith("llm_judge"):
            calls += int(v.get("calls", 0))
    return f1, ci, calls


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="runs/figures/fig3_cascade")
    args = ap.parse_args()

    datasets = [
        {
            "name": "WikiContradict (k=5)",
            "short": "wiki_k5",
            "baseline_summary": "runs/baseline_wikicontradict/summary.json",
            "baseline_cost": "runs/baseline_wikicontradict/cost.jsonl",
            "m5_sweep": "runs/m5_wiki/sweep_summary.json",
            "cascade_summary": "runs/m5_wiki_cascade/cascade_summary.json",
            "cascade_cost": "runs/m5_wiki_cascade/cost.jsonl",
        },
        {
            "name": "ContraDoc (k=20)",
            "short": "contradoc_k20",
            "baseline_summary": "runs/baseline_contradoc_k20/summary.json",
            "baseline_cost": "runs/baseline_contradoc_k20/cost.jsonl",
            "m5_sweep": "runs/m5_contradoc_k20/sweep_summary.json",
            "cascade_summary": "runs/m5_contradoc_k20_cascade/cascade_summary.json",
            "cascade_cost": "runs/m5_contradoc_k20_cascade/cost.jsonl",
        },
    ]

    rows = []
    for d in datasets:
        bf1, bci, bcalls = _baseline_f1_ci(Path(d["baseline_summary"]))
        bcost = _sum_cost(Path(d["baseline_cost"]))
        mf1, mci, mthreshold = _best_m5only(Path(d["m5_sweep"]))
        cf1, cci, ccalls = _best_cascade(Path(d["cascade_summary"]))
        ccost = _sum_cost(Path(d["cascade_cost"]))
        rows.append(
            {
                "name": d["name"],
                "short": d["short"],
                "baseline": (bf1, bci, bcost, bcalls, "openai4.1-mini"),
                "m5_only": (mf1, mci, 0.0, 0, f"LightGBM ({mthreshold})"),
                "cascade": (cf1, cci, ccost, ccalls, "openai4.1"),
            }
        )

    fig, axes = plt.subplots(1, len(rows), figsize=(5.0 * len(rows), 4.0))
    if len(rows) == 1:
        axes = [axes]

    markers = {"baseline": "o", "m5_only": "s", "cascade": "D"}
    colors = {"baseline": "#999999", "m5_only": "#4C72B0", "cascade": "#C44E52"}
    labels = {
        "baseline": "Baseline",
        "m5_only": "M5-only",
        "cascade": "Cascade",
    }

    for ax, r in zip(axes, rows):
        for tag in ("baseline", "m5_only", "cascade"):
            f1, ci, cost, calls, note = r[tag]
            # Plot at log(cost+0.001) to avoid log(0). For M5-only place at $0.001.
            x = max(cost, 0.001)
            lo_err = max(f1 - ci[0], 0.0)
            hi_err = max(ci[1] - f1, 0.0)
            errs = [[lo_err], [hi_err]]
            ax.errorbar(
                [x], [f1], yerr=errs, fmt=markers[tag], color=colors[tag],
                markersize=10, capsize=4, linewidth=1.5, label=labels[tag],
            )
            ax.annotate(
                f" {tag}\n F1={f1:.3f}",
                (x, f1), xytext=(7, 5), textcoords="offset points",
                fontsize=10, color="red",
            )
        ax.set_xscale("log")
        ax.set_xlabel("LLM judge cost (USD, log)", fontsize=16, color="red")
        ax.set_ylabel("F1", fontsize=16, color="red")
        ax.set_title(r["name"], fontsize=13, color="red")
        ax.tick_params(axis="both", labelsize=12, labelcolor="red")
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.set_xlim(left=5e-4)
        if r["short"] == "wiki_k5":
            ax.set_ylim(bottom=0.40)
        ax.legend(loc="lower left", fontsize=14, framealpha=0.9, labelcolor="red")

    fig.tight_layout()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=180)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"[fig3] wrote {out}.png / {out}.pdf")

    tbl = ["# Fig.3 LLM cascade Pareto\n",
           "| Dataset | Stage | LLM | Calls | USD | F1 | F1 CI95 |",
           "|---|---|---|---:|---:|---:|---|"]
    for r in rows:
        for tag in ("baseline", "m5_only", "cascade"):
            f1, ci, cost, calls, note = r[tag]
            tbl.append(
                f"| {r['name']} | {tag} | {note} | {calls} | "
                f"${cost:.3f} | {f1:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] |"
            )
    Path("runs/fig3_table.md").write_text("\n".join(tbl) + "\n", encoding="utf-8")
    print("[fig3] wrote runs/fig3_table.md")


if __name__ == "__main__":
    main()
