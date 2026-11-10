"""Repair VitaminC surface features and retrain M5 from cached artifacts.

The original artifact stored a directional length ratio and a zero placeholder
for character-trigram Jaccard.  This script computes the documented symmetric
ratio and actual Jaccard value from the texts already present in features.jsonl,
then rebuilds OOF predictions, the final model, and the threshold sweep.  It
does not run an embedding model or NLI model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from bigdata2026.metrics import bootstrap_f1_ci, detection_scores
from bigdata2026.schemas import ContradictionPair
from bigdata2026.scripts.train_m5 import FEATURE_NAMES
from bigdata2026.stages.learned_filter import (
    LearnedFilter,
    LearnedFilterConfig,
    _char_ngrams,
    _jaccard,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="runs/m5_vitaminc")
    parser.add_argument("--input", default="data/vitaminc.jsonl")
    parser.add_argument("--num-boost-round", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    feature_path = run_dir / "features.jsonl"
    rows = _read_jsonl(feature_path)
    source = _read_jsonl(Path(args.input))
    page_by_id = {
        str(row["id"]): str(row.get("page", row["id"])) for row in source
    }
    summary_path = run_dir / "sweep_summary.json"
    old_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    thresholds = [float(value) for value in old_summary["thresholds"]]

    X_rows: list[list[float]] = []
    y: list[int] = []
    groups: list[str] = []
    pairs: list[tuple[str, str]] = []
    for row in rows:
        text_a = str(row.get("text_a", ""))
        text_b = str(row.get("text_b", ""))
        la = len(text_a)
        lb = len(text_b)
        row["features"]["len_ratio"] = (
            min(la, lb) / max(la, lb) if max(la, lb) else 0.0
        )
        row["features"]["ngram_jaccard"] = _jaccard(
            _char_ngrams(text_a), _char_ngrams(text_b)
        )
        X_rows.append([float(row["features"][name]) for name in FEATURE_NAMES])
        y.append(int(row["label"]))
        pairs.append((str(row["a"]), str(row["b"])))
        source_id = str(row["a"]).split(":", 1)[-1]
        groups.append(page_by_id.get(source_id, source_id))

    X = np.asarray(X_rows, dtype=np.float32)
    labels = np.asarray(y, dtype=np.float32)
    group_array = np.asarray(groups)
    config = LearnedFilterConfig(num_boost_round=args.num_boost_round)
    model = LearnedFilter(config)
    oof = model.cross_val_predict(
        X, labels, group_array,
        n_splits=max(2, min(int(old_summary["n_folds"]), len(set(groups)))),
    )
    gold_pairs = [
        ContradictionPair(id_a=a, id_b=b, source="gold")
        for (a, b), label in zip(pairs, y)
        if label
    ]
    sweep: list[dict[str, Any]] = []
    for threshold in thresholds:
        predicted = [
            ContradictionPair(id_a=a, id_b=b, source="m5")
            for (a, b), score in zip(pairs, oof)
            if score >= threshold
        ]
        metric = detection_scores(predicted, gold_pairs)
        lo, hi = bootstrap_f1_ci(predicted, gold_pairs, seed=args.seed)
        sweep.append(
            {
                "threshold": threshold,
                "n_selected": len(predicted),
                "precision": metric.precision,
                "recall": metric.recall,
                "f1": metric.f1,
                "f1_ci95": [lo, hi],
            }
        )

    final = LearnedFilter(config)
    final.fit(X, labels)
    assert final.model is not None
    final.model.save_model(str(run_dir / "lgbm.txt"))
    importances = {
        name: float(value)
        for name, value in zip(
            FEATURE_NAMES,
            final.model.feature_importance(importance_type="gain"),
        )
    }
    (run_dir / "feature_importance.json").write_text(
        json.dumps(importances, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with feature_path.open("w", encoding="utf-8") as handle:
        for row, score in zip(rows, oof):
            row["p_oof"] = float(score)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (run_dir / "oof_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for (a, b), score in zip(pairs, oof):
            handle.write(
                json.dumps({"a": a, "b": b, "p_oof": float(score)}, ensure_ascii=False)
                + "\n"
            )

    old_summary["results"] = sweep
    old_summary["feature_importance_gain"] = importances
    old_summary.pop("nested_cv", None)
    old_summary["surface_feature_repair"] = {
        "len_ratio": "min(character lengths) / max(character lengths)",
        "ngram_jaccard": "Jaccard overlap of whitespace-stripped character trigrams",
        "reused_cached_nli_and_cosine": True,
    }
    summary_path.write_text(
        json.dumps(old_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    best = max(sweep, key=lambda row: row["f1"])
    print(
        f"[vitaminc-repair] {len(rows)} pairs; best grid F1={best['f1']:.3f} "
        f"at tau={best['threshold']}; rebuilt cached features and model"
    )


if __name__ == "__main__":
    main()
