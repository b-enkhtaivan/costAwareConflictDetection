"""M3 ablation: bi-NLI threshold sweep (no LightGBM, no LLM).

For each dataset, read cached NLI features and sweep a single threshold on
``max(fwd.max, rev.max)`` — the M3 (bi-NLI only) operating point. This
isolates the contribution of the LightGBM fusion in M5.

Outputs ``runs/m3_ablation/{dataset}_summary.json`` and prints a markdown
summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from bigdata2026.metrics import bootstrap_f1_ci, detection_scores
from bigdata2026.runner import _load_dataset
from bigdata2026.schemas import ContradictionPair, RunConfig


def _load_nli(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _sweep(
    rows: list[dict],
    gold_pairs: list[ContradictionPair],
    thresholds: list[float],
) -> list[dict]:
    pair_keys = [frozenset({r["a"], r["b"]}) for r in rows]
    scores = np.array(
        [max(r["fwd"]["max"], r["rev"]["max"]) for r in rows],
        dtype=np.float32,
    )
    out = []
    for tau in thresholds:
        selected = [pk for pk, s in zip(pair_keys, scores) if s >= tau]
        pred_pairs = [
            ContradictionPair(id_a=list(pk)[0], id_b=list(pk)[1])
            for pk in selected
        ]
        det = detection_scores(pred_pairs, gold_pairs)
        lo, hi = bootstrap_f1_ci(pred_pairs, gold_pairs, n_resamples=500, seed=0)
        out.append(
            {
                "threshold": float(tau),
                "n_selected": len(selected),
                "precision": det.precision,
                "recall": det.recall,
                "f1": det.f1,
                "f1_ci95": [lo, hi],
            }
        )
    return out


def _load_vitaminc_gold(path: Path) -> list[ContradictionPair]:
    """Build gold REFUTES pairs from data/vitaminc.jsonl (natural pairing)."""
    gold: list[ContradictionPair] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            if str(o.get("label", "")).upper() == "REFUTES":
                gold.append(
                    ContradictionPair(id_a=f"c:{o['id']}", id_b=f"e:{o['id']}")
                )
    return gold


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--specs",
        nargs="*",
        default=[
            "wiki:configs/baseline_wikicontradict.yaml:runs/m5_nli_features_wiki/nli_features.jsonl",
            "contradoc:configs/baseline_contradoc.yaml:runs/m5_nli_features_contradoc/nli_features.jsonl",
            "vitaminc:data/vitaminc.jsonl:runs/m5_nli_features_vitaminc/nli_features.jsonl",
            "conflicts:configs/baseline_conflicts.yaml:runs/m5_nli_features_conflicts/nli_features.jsonl",
        ],
        help=(
            "Format: name:config_yaml:nli_features_jsonl  "
            "(VitaminC uses data/vitaminc.jsonl directly in slot 2)"
        ),
    )
    ap.add_argument(
        "--thresholds",
        default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95",
    )
    ap.add_argument("--output-dir", default="runs/m3_ablation")
    args = ap.parse_args()
    thresholds = [float(t) for t in args.thresholds.split(",")]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    md = ["# M3 (bi-NLI) ablation\n", "| Dataset | τ | P | R | F1 | F1 CI95 | N selected |", "|---|---:|---:|---:|---:|---|---:|"]
    for spec in args.specs:
        name, cfg_path, nli_path = spec.split(":", 2)
        if name == "vitaminc":
            # VitaminC bypasses _load_dataset (paired NLI on natural rows).
            gold_pairs = _load_vitaminc_gold(Path(cfg_path))
        else:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = RunConfig(**yaml.safe_load(f))
            dataset = _load_dataset(cfg.dataset)
            gold_pairs = dataset.gold_pairs
        rows = _load_nli(Path(nli_path))
        results = _sweep(rows, gold_pairs, thresholds)
        summary = {
            "name": name,
            "n_pairs": len(rows),
            "n_gold": len(gold_pairs),
            "results": results,
        }
        out_path = out_dir / f"{name}_summary.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        best = max(results, key=lambda r: r["f1"])
        print(
            f"[m3-ablate] {name}: best F1={best['f1']:.3f} @τ={best['threshold']:.2f}"
            f" (P={best['precision']:.3f} R={best['recall']:.3f}) -> {out_path}"
        )
        for r in results:
            md.append(
                f"| {name} | {r['threshold']:.2f} | {r['precision']:.3f} | "
                f"{r['recall']:.3f} | {r['f1']:.3f} | "
                f"[{r['f1_ci95'][0]:.3f}, {r['f1_ci95'][1]:.3f}] | {r['n_selected']} |"
            )

    md_path = out_dir / "table.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[m3-ablate] wrote {md_path}")


if __name__ == "__main__":
    main()
