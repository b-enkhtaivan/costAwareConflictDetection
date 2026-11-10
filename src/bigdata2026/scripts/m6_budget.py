"""M6 — Budget-constrained selection: top-B by M5 score.

For each dataset, sweep B = number of pairs selected (the "review budget" or
equivalently the number of LLM calls if the top-B pairs are then judged), and
compute precision / recall / F1 against the gold pairs.

This produces an explicit budget-quality curve, which is the operational
counterpart to the threshold sweep in Fig.4: a deployment that has a fixed
USD or human-review budget can pick the operating B directly.

Input: ``runs/{name}/oof_predictions.jsonl`` (or ``features.jsonl`` if needed)
plus the dataset config to recover gold pairs.

Outputs in ``runs/m6_budget/``:
  {name}_curve.json    — per-B numbers (P, R, F1, n_pred, n_gold, cumulative)
  table.md             — markdown table for paper
  ../figures/fig_m6_budget.{png,pdf}  — multi-dataset budget curves
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from bigdata2026.runner import _load_dataset
from bigdata2026.schemas import RunConfig


def _load_oof(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _gold_set_for(name: str, cfg_path: str) -> set[frozenset[str]]:
    if name == "vitaminc":
        from bigdata2026.datasets.vitaminc import load_vitaminc

        ds = load_vitaminc(cfg_path)
    else:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = RunConfig(**yaml.safe_load(f))
        ds = _load_dataset(cfg.dataset)
    return {frozenset({p.id_a, p.id_b}) for p in ds.gold_pairs}


def _sweep_budget(oof: list[dict], gold: set[frozenset[str]], budgets: list[int]) -> list[dict]:
    # Rank by descending p_oof.
    ranked = sorted(oof, key=lambda r: -r["p_oof"])
    n_gold = len(gold)
    out = []
    for B in budgets:
        sel = ranked[:B]
        tp = sum(1 for r in sel if frozenset({r["a"], r["b"]}) in gold)
        fp = len(sel) - tp
        fn = n_gold - tp
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = 2 * p * r / max(1e-12, p + r) if (p + r) > 0 else 0.0
        out.append(
            {
                "B": B,
                "n_pred": len(sel),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": p,
                "recall": r,
                "f1": f1,
                "min_p_at_B": float(sel[-1]["p_oof"]) if sel else None,
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--specs",
        nargs="*",
        default=[
            "wiki:runs/m5_wiki/endpoint_disjoint_predictions.jsonl:configs/baseline_wikicontradict.yaml",
            "contradoc_k20:runs/m5_contradoc_k20/endpoint_disjoint_predictions.jsonl:configs/baseline_contradoc_k20.yaml",
            "vitaminc:runs/m5_vitaminc/oof_predictions.jsonl:data/vitaminc.jsonl",
            "conflicts:runs/m5_conflicts/oof_predictions.jsonl:configs/baseline_conflicts.yaml",
        ],
    )
    ap.add_argument("--output-dir", default="runs/m6_budget")
    ap.add_argument("--fig-dir", default="runs/figures")
    args = ap.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    curves: dict[str, list[dict]] = {}
    summary_rows: list[tuple[str, dict, dict]] = []  # (name, best_f1_row, total_info)

    for spec in args.specs:
        name, oof_path, cfg_path = spec.split(":", 2)
        oof = _load_oof(Path(oof_path))
        gold = _gold_set_for(name, cfg_path)
        n = len(oof)
        n_gold = len(gold)
        # Geometric + linear sweep so the curve has resolution where it matters.
        budgets = sorted(
            set(
                [25, 50, 100, 200, 500, 1000, 2000, 5000]
                + [int(round(n * frac)) for frac in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)]
            )
        )
        budgets = [B for B in budgets if 0 < B <= n]
        curve = _sweep_budget(oof, gold, budgets)
        curves[name] = curve
        (out_dir / f"{name}_curve.json").write_text(
            json.dumps(
                {
                    "name": name,
                    "n_pairs": n,
                    "n_gold": n_gold,
                    "budgets": budgets,
                    "curve": curve,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        best = max(curve, key=lambda r: r["f1"])
        summary_rows.append((name, best, {"n_pairs": n, "n_gold": n_gold}))
        print(
            f"[m6] {name}: n={n} gold={n_gold} best F1={best['f1']:.3f} @B={best['B']} "
            f"(P={best['precision']:.3f} R={best['recall']:.3f})"
        )

    # Markdown roll-up.
    lines = ["# M6 — Budget-constrained selection (top-B by M5 score)", ""]
    lines.append("| Dataset | n pairs | n gold | B at best F1 | P | R | F1 | min p@B |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, best, info in summary_rows:
        lines.append(
            f"| {name} | {info['n_pairs']} | {info['n_gold']} | {best['B']} "
            f"| {best['precision']:.3f} | {best['recall']:.3f} | **{best['f1']:.3f}** "
            f"| {best['min_p_at_B']:.4f} |"
        )
    # Per-dataset, also show a few canonical B points (0.5%, 1%, 5%, 10%, 50%, 100%).
    lines += ["", "## Per-budget trade-off (Wiki / ContraDoc-k20 / Conflicts / VitaminC)", ""]
    lines.append("| Dataset | B | %total | P | R | F1 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name, _, info in summary_rows:
        n = info["n_pairs"]
        curve = curves[name]
        target_fracs = [0.005, 0.01, 0.05, 0.1, 0.5, 1.0]
        for frac in target_fracs:
            B_target = int(round(n * frac))
            # closest entry in curve
            row = min(curve, key=lambda r: abs(r["B"] - B_target))
            lines.append(
                f"| {name} | {row['B']} | {100.0 * row['B'] / n:.1f}% "
                f"| {row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} |"
            )
    (out_dir / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[m6] wrote {out_dir}/table.md")

    # Plot.
    try:
        import matplotlib

        matplotlib.use("Agg")
        matplotlib.rcParams["pdf.fonttype"] = 42
        matplotlib.rcParams["ps.fonttype"] = 42
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
        ax_f, ax_pr = axes
        colors = {"wiki": "C0", "contradoc_k20": "C1", "conflicts": "C2", "vitaminc": "C3"}
        for name, curve in curves.items():
            color = colors.get(name, "k")
            # x = fraction of pairs reviewed (LLM budget proxy)
            n = next(info["n_pairs"] for nm, _, info in summary_rows if nm == name)
            xs = [r["B"] / n for r in curve]
            ax_f.plot(xs, [r["f1"] for r in curve], "-o", color=color, label=name, ms=3)
            ax_pr.plot([r["recall"] for r in curve], [r["precision"] for r in curve],
                       "-o", color=color, label=name, ms=3)

        ax_f.set_xscale("log")
        ax_f.set_xlabel("Review budget B / n pairs (log scale)", fontsize=16, color="black")
        ax_f.set_ylabel("F1", fontsize=16, color="black")
        ax_f.set_title("Budget vs F1", fontsize=13, color="black")
        ax_f.tick_params(axis="both", labelsize=12, labelcolor="black")
        ax_f.grid(True, alpha=0.3)
        ax_f.legend(fontsize=10, labelcolor="black")

        ax_pr.set_xlabel("Recall", fontsize=16, color="black")
        ax_pr.set_ylabel("Precision", fontsize=16, color="black")
        ax_pr.set_title("Precision–Recall under top-B selection", fontsize=13,
                        color="black")
        ax_pr.tick_params(axis="both", labelsize=12, labelcolor="black")
        ax_pr.set_xlim(0, 1.02)
        ax_pr.set_ylim(0, 1.02)
        ax_pr.grid(True, alpha=0.3)
        ax_pr.legend(fontsize=10, labelcolor="black")

        plt.tight_layout()
        plt.savefig(fig_dir / "fig_m6_budget.png", dpi=160)
        plt.savefig(fig_dir / "fig_m6_budget.pdf")
        plt.close(fig)
        print(f"[m6] wrote {fig_dir}/fig_m6_budget.png/.pdf")
    except Exception as e:
        print(f"[m6] plot skipped: {e}")


if __name__ == "__main__":
    main()
