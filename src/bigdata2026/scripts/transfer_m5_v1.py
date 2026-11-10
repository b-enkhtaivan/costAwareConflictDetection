"""Transfer-eval the trained M5 v1 LightGBM model on English benchmarks.

Goal
----
Quantify how the JQaRA-trained M5 model generalizes to WikiContradict and
ContraDoc. Builds candidate pairs the same way the English baselines do
(topk on multilingual-e5-large), constructs the 11-dim feature vector with
**NLI features zeroed (no English NLI cache yet)**, applies the v1 model,
and sweeps the M5 probability threshold for the M5-only operating mode.

This is a controlled diagnostic: since M5 v1 importance is dominated by
``ngram_jaccard`` (a JQaRA shortcut), we expect transfer to collapse —
that is the intended evidence for the Fig.4 / Discussion narrative.

Outputs land under ``runs/m5_v1_transfer/<dataset>/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import yaml

from bigdata2026.metrics import bootstrap_f1_ci, detection_scores
from bigdata2026.runner import _embed, _load_dataset
from bigdata2026.schemas import ContradictionPair, RunConfig
from bigdata2026.stages import candidate_gen
from bigdata2026.stages.learned_filter import (
    FeatureVector,
    _char_ngrams,
    _jaccard,
)
from bigdata2026.scripts.train_m5 import FEATURE_NAMES, _cos_sims


def _build_features_no_nli(
    records_by_id,
    pairs: list[tuple[str, str]],
    cos_sims: dict[tuple[str, str], float],
) -> np.ndarray:
    rows = []
    for pair in pairs:
        a, b = pair
        ra, rb = records_by_id[a], records_by_id[b]
        la, lb = len(ra.text), len(rb.text)
        fv = FeatureVector(
            cos_sim=float(cos_sims.get(pair, 0.0)),
            len_a=float(la),
            len_b=float(lb),
            len_ratio=float(min(la, lb)) / float(max(la, lb)) if max(la, lb) > 0 else 0.0,
            ngram_jaccard=_jaccard(_char_ngrams(ra.text), _char_ngrams(rb.text)),
        )
        rows.append(fv.as_array())
    return (
        np.vstack(rows) if rows else np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Target dataset config (e.g. configs/baseline_wikicontradict.yaml)")
    ap.add_argument("--model", default="runs/m5_v1/lgbm.txt")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument(
        "--thresholds",
        default="0.01,0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99",
    )
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = RunConfig(**yaml.safe_load(f))

    dataset = _load_dataset(cfg.dataset)
    records_by_id = {r.id: r for r in dataset.records}

    emb_model = cfg.candidate_gen.get(
        "embedding_model", "intfloat/multilingual-e5-large"
    )
    emb_backend = cfg.candidate_gen.get("embedding_backend", "local")
    embeddings = _embed(dataset.records, emb_model, backend=emb_backend)
    pairs = candidate_gen.generate(
        cfg.candidate_gen["method"],
        dataset.records,
        embeddings,
        **{
            k: v
            for k, v in cfg.candidate_gen.items()
            if k not in {"method", "embedding_model", "embedding_backend"}
        },
        seed=cfg.seed,
    )
    cos_sims = _cos_sims(pairs, dataset.records, embeddings)
    X = _build_features_no_nli(records_by_id, pairs, cos_sims)

    booster = lgb.Booster(model_file=args.model)
    probs = booster.predict(X)

    gold_set = dataset.gold_set()
    y = np.array(
        [1 if frozenset({a, b}) in gold_set else 0 for a, b in pairs], dtype=int
    )
    n_pos_in_candidates = int(y.sum())
    print(
        f"[transfer] {len(pairs)} pairs, gold-in-candidates={n_pos_in_candidates}, "
        f"total_gold={len(dataset.gold_pairs)}, recall_ceiling="
        f"{n_pos_in_candidates / max(1, len(dataset.gold_pairs)):.3f}"
    )

    thresholds = [float(t.strip()) for t in args.thresholds.split(",")]
    sweep: list[dict[str, Any]] = []
    for tau in thresholds:
        selected = [pairs[i] for i, p in enumerate(probs) if p >= tau]
        pred = [ContradictionPair(id_a=a, id_b=b, source="m5_v1") for a, b in selected]
        s = detection_scores(pred, dataset.gold_pairs)
        lo, hi = bootstrap_f1_ci(pred, dataset.gold_pairs, seed=cfg.seed)
        sweep.append(
            {
                "threshold": tau,
                "n_selected": len(selected),
                "precision": s.precision,
                "recall": s.recall,
                "f1": s.f1,
                "f1_ci95": [lo, hi],
            }
        )
        print(
            f"  tau={tau:.2f}  selected={len(selected):5d}  "
            f"P={s.precision:.3f} R={s.recall:.3f} F1={s.f1:.3f}"
        )

    # Distribution of M5 probabilities
    summary = {
        "config": args.config,
        "model": args.model,
        "n_pairs": len(pairs),
        "n_gold_total": len(dataset.gold_pairs),
        "n_gold_in_candidates": n_pos_in_candidates,
        "recall_ceiling": n_pos_in_candidates / max(1, len(dataset.gold_pairs)),
        "feature_names": FEATURE_NAMES,
        "nli_features_zeroed": True,
        "prob_quantiles": {
            "min": float(probs.min()),
            "p25": float(np.quantile(probs, 0.25)),
            "p50": float(np.quantile(probs, 0.5)),
            "p75": float(np.quantile(probs, 0.75)),
            "max": float(probs.max()),
        },
        "results": sweep,
    }
    (out_dir / "transfer_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "predictions.jsonl").write_text(
        "\n".join(
            json.dumps(
                {"a": a, "b": b, "p_m5": float(p), "label": int(l)},
                ensure_ascii=False,
            )
            for (a, b), p, l in zip(pairs, probs, y)
        ),
        encoding="utf-8",
    )
    print(f"[transfer] wrote {out_dir / 'transfer_summary.json'}")


if __name__ == "__main__":
    main()
