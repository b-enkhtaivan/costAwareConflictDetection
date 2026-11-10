"""Fig.2: NLI model comparison on English Wiki (mDeBERTa-v3 vs DeBERTa-v3-large).

Two grouped bar charts:
- Left:  bi-NLI-only endpoint-disjoint nested-threshold F1, per (k, model)
- Right: LightGBM endpoint-disjoint nested-CV held-out F1, per (k, model)

Inputs:
  M5 sweeps:
    runs/m5_wiki/sweep_summary.json                (k=5, mDeBERTa)
    runs/m5_wiki_k10/sweep_summary.json            (k=10, mDeBERTa)
    runs/m5_wiki_debertaL/sweep_summary.json       (k=5, DeBERTa-large)
    runs/m5_wiki_k10_debertaL/sweep_summary.json   (k=10, DeBERTa-large)

  Bi-NLI features:
    runs/m5_wiki/features.jsonl                (k=5, mDeBERTa)
    runs/m5_wiki_k10/features.jsonl            (k=10, mDeBERTa)
    runs/m5_wiki_debertaL/features.jsonl       (k=5, DeBERTa-L)
    runs/m5_wiki_k10_debertaL/features.jsonl   (k=10, DeBERTa-L)

Output: runs/figures/fig2_nli_model.{png,pdf}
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
import numpy as np

from bigdata2026.scripts.ablation_compact import (
    ALL_FEATURES,
    HEADLINE_TAUS,
    _best_f1,
    _load,
    _natural_group,
    _record_fold_map,
)


def _best(path: Path, key_path: tuple[str, ...] = ("m5_only", "f1")) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    rows = d["results"]
    def score(r: dict) -> float:
        x = r
        for k in key_path:
            x = x[k]
        return x
    return max(rows, key=score)


def _f1_pair(row: dict, key_path: tuple[str, ...]) -> tuple[float, tuple[float, float]]:
    x = row
    for k in key_path[:-1]:
        x = x[k]
    f1 = x["f1"]
    ci = x.get("f1_ci95", [f1, f1])
    return f1, (ci[0], ci[1])


def _bootstrap_binary_f1(
    decisions: np.ndarray,
    labels: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """Pair bootstrap matching the paper's predicted/gold-union F1 CI."""
    pred = np.asarray(decisions, dtype=bool)
    gold = np.asarray(labels, dtype=bool)
    keep = pred | gold
    pred = pred[keep]
    gold = gold[keep]
    rng = np.random.default_rng(seed)
    f1s = np.empty(n_resamples, dtype=np.float64)
    for index in range(n_resamples):
        sample = rng.integers(0, len(pred), size=len(pred))
        p = pred[sample]
        g = gold[sample]
        tp = int(np.sum(p & g))
        fp = int(np.sum(p & ~g))
        fn = int(np.sum(~p & g))
        f1s[index] = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return float(np.quantile(f1s, 0.025)), float(np.quantile(f1s, 0.975))


def _gather_bi_nli_nested(specs):
    """Select each bi-NLI threshold without using its endpoint-held-out pairs."""
    out = {}
    grid = np.asarray(HEADLINE_TAUS["wiki"], dtype=np.float64)
    for k, model, path in specs:
        X, y, _, _, _, pairs = _load(Path(path))
        scores = np.maximum(
            X[:, ALL_FEATURES.index("nli_fwd_max")],
            X[:, ALL_FEATURES.index("nli_rev_max")],
        )
        group_a = np.asarray([_natural_group(a) for a, _ in pairs])
        group_b = np.asarray([_natural_group(b) for _, b in pairs])
        folds = _record_fold_map(set(group_a.tolist()) | set(group_b.tolist()))
        keys = [
            tuple(sorted({folds[str(a)], folds[str(b)]}))
            for a, b in zip(group_a, group_b)
        ]
        decisions = np.zeros(len(y), dtype=bool)
        thresholds = []
        for key in sorted(set(keys)):
            held = set(key)
            test = np.asarray([value == key for value in keys])
            train = np.asarray([
                folds[str(a)] not in held and folds[str(b)] not in held
                for a, b in zip(group_a, group_b)
            ])
            threshold = _best_f1(scores[train], y[train], grid)[3]
            decisions[test] = scores[test] >= threshold
            thresholds.append(float(threshold))
        tp = int(np.sum(decisions & (y == 1)))
        fp = int(np.sum(decisions & (y == 0)))
        fn = int(np.sum(~decisions & (y == 1)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        ci = _bootstrap_binary_f1(decisions, y)
        out[(k, model)] = (
            f1,
            ci,
            "endpoint-disjoint nested " + "/".join(f"{x:g}" for x in thresholds),
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="runs/figures/fig2_nli_model")
    args = ap.parse_args()

    m5_specs = [
        ("k=5",  "mDeBERTa-v3", "runs/m5_wiki/sweep_summary.json"),
        ("k=5",  "DeBERTa-v3-large", "runs/m5_wiki_debertaL/sweep_summary.json"),
        ("k=10", "mDeBERTa-v3", "runs/m5_wiki_k10/sweep_summary.json"),
        ("k=10", "DeBERTa-v3-large", "runs/m5_wiki_k10_debertaL/sweep_summary.json"),
    ]
    nli_specs = [
        ("k=5",  "mDeBERTa-v3", "runs/m5_wiki/features.jsonl"),
        ("k=5",  "DeBERTa-v3-large", "runs/m5_wiki_debertaL/features.jsonl"),
        ("k=10", "mDeBERTa-v3", "runs/m5_wiki_k10/features.jsonl"),
        ("k=10", "DeBERTa-v3-large", "runs/m5_wiki_k10_debertaL/features.jsonl"),
    ]

    def gather(specs, key_path):
        out = {}
        for k, model, path in specs:
            b = _best(Path(path), key_path)
            # key_path ends in "f1"; the path *before* "f1" identifies the metric dict
            f1, ci = _f1_pair(b, key_path)
            out[(k, model)] = (f1, ci, b.get("threshold", b.get("tau", 0)))
        return out

    def gather_m5_nested(specs):
        out = {}
        for k, model, path in specs:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            endpoint = data.get("endpoint_disjoint_cv")
            if endpoint:
                metric = endpoint["m5_only"]
                f1 = float(metric["f1"])
                ci = metric.get("f1_ci95", [f1, f1])
                low, high = endpoint["threshold_range"]
                threshold_note = f"endpoint-disjoint nested {low:g}--{high:g}"
                out[(k, model)] = (f1, (ci[0], ci[1]), threshold_note)
            elif data.get("nested_cv"):
                nested = data["nested_cv"]
                metric = nested["m5_only"]
                f1 = float(metric["f1"])
                ci = metric.get("f1_ci95", [f1, f1])
                threshold_note = "nested " + "/".join(
                    f"{value:g}" for value in nested["fold_thresholds"]
                )
                out[(k, model)] = (f1, (ci[0], ci[1]), threshold_note)
            else:
                raise ValueError(
                    f"{path}: missing endpoint_disjoint_cv; run "
                    "recompute_endpoint_disjoint_m5 first"
                )
        return out

    m5 = gather_m5_nested(m5_specs)
    nli = _gather_bi_nli_nested(nli_specs)

    ks = ["k=5", "k=10"]
    models = ["mDeBERTa-v3", "DeBERTa-v3-large"]
    colors = {"mDeBERTa-v3": "#4C72B0", "DeBERTa-v3-large": "#DD8452"}

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=False)
    width = 0.36
    x = np.arange(len(ks))

    for ax, data, title in [
        (axes[0], nli, "Bidirectional NLI only"),
        (axes[1], m5, "LightGBM fusion (nested CV)"),
    ]:
        for i, model in enumerate(models):
            f1s = [data[(k, model)][0] for k in ks]
            lows = [data[(k, model)][1][0] for k in ks]
            highs = [data[(k, model)][1][1] for k in ks]
            errs = [[f - lo for f, lo in zip(f1s, lows)],
                    [hi - f for f, hi in zip(f1s, highs)]]
            bars = ax.bar(
                x + (i - 0.5) * width, f1s, width,
                yerr=errs, capsize=3,
                color=colors[model], label=model, edgecolor="black", linewidth=0.5,
            )
            for j, b in enumerate(bars):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + 0.005,
                    f"{f1s[j]:.3f}",
                    ha="center", va="bottom", fontsize=10, color="black",
                )
        ax.set_xticks(x)
        ax.set_xticklabels(ks)
        ax.set_xlabel("Candidate-gen top-k", fontsize=16, color="black")
        ax.set_ylabel("F1", fontsize=16, color="black")
        ax.set_title(title, fontsize=13, color="black")
        ax.tick_params(axis="both", labelsize=12, labelcolor="black")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_ylim(0, max(0.95, max(d[0] for d in data.values()) * 1.15))

    axes[0].legend(loc="upper right", framealpha=0.9, fontsize=11,
                   labelcolor="black")
    fig.tight_layout()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=180)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"[fig2] wrote {out}.png / {out}.pdf")

    # Also dump the numeric table
    tbl = ["# Fig.2 NLI model comparison (WikiContradict EN)\n",
           "| Stage | k | NLI model | F1 | F1 CI95 | threshold selection |",
           "|---|---:|---|---:|---|---:|"]
    for stage_name, data in [("Bidirectional NLI", nli), ("LightGBM fusion", m5)]:
        for k in ks:
            for model in models:
                f1, ci, threshold = data[(k, model)]
                threshold_note = (
                    f"τ={threshold:.2f}" if isinstance(threshold, (int, float)) else threshold
                )
                tbl.append(
                    f"| {stage_name} | {k} | {model} | {f1:.3f} | "
                    f"[{ci[0]:.3f}, {ci[1]:.3f}] | {threshold_note} |"
                )
    Path("runs/fig2_table.md").write_text("\n".join(tbl) + "\n", encoding="utf-8")
    print("[fig2] wrote runs/fig2_table.md")


if __name__ == "__main__":
    main()
