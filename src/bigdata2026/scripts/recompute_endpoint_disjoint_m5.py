"""Recompute M5 predictions without sharing either endpoint across train/test.

Top-k retrieval creates many cross-document candidate pairs.  Grouping a pair
by only its first endpoint therefore does not stop its second endpoint from
appearing in the training data.  This script assigns natural records to five
folds and cross-fits each candidate with a model trained on pairs containing
neither endpoint fold.  Thresholds are selected by an inner endpoint-disjoint
cross-fit on the outer training records.  Cached pair features are reused, so
no embeddings, NLI model, or API calls are required.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from sklearn.model_selection import KFold

from bigdata2026.scripts.recompute_nested_m5 import (
    DatasetSpec,
    SPECS,
    _load_run,
    _pair_metrics,
)
from bigdata2026.stages.learned_filter import LearnedFilterConfig


SUPPORTED = tuple(
    spec
    for spec in SPECS
    if spec.name.startswith("wiki") or spec.name.startswith("contradoc")
)


def _fold_map(groups: np.ndarray, n_splits: int, seed: int) -> dict[str, int]:
    unique = np.asarray(sorted(set(str(value) for value in groups)))
    splits = min(n_splits, len(unique))
    if splits < 2:
        raise ValueError("at least two natural groups are required")
    result: dict[str, int] = {}
    cv = KFold(n_splits=splits, shuffle=True, random_state=seed)
    for fold, (_, test) in enumerate(cv.split(unique)):
        for index in test:
            result[str(unique[index])] = fold
    return result


def _pair_keys(
    group_a: np.ndarray,
    group_b: np.ndarray,
    folds: dict[str, int],
) -> list[tuple[int, ...]]:
    return [
        tuple(sorted({folds[str(a)], folds[str(b)]}))
        for a, b in zip(group_a, group_b)
    ]


def _train_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    config: LearnedFilterConfig,
) -> np.ndarray:
    model = lgb.train(
        config.params,
        lgb.Dataset(X_train, label=y_train),
        num_boost_round=config.num_boost_round,
    )
    return np.asarray(model.predict(X_test), dtype=np.float64)


def _endpoint_crossfit_scores(
    X: np.ndarray,
    y: np.ndarray,
    group_a: np.ndarray,
    group_b: np.ndarray,
    allowed_groups: set[str],
    n_splits: int,
    seed: int,
    config: LearnedFilterConfig,
) -> np.ndarray:
    """Return a score for each allowed pair from a model seeing neither endpoint."""
    allowed_mask = np.asarray(
        [str(a) in allowed_groups and str(b) in allowed_groups
         for a, b in zip(group_a, group_b)],
        dtype=bool,
    )
    indices = np.flatnonzero(allowed_mask)
    local_a = group_a[indices]
    local_b = group_b[indices]
    folds = _fold_map(np.asarray(sorted(allowed_groups)), n_splits, seed)
    keys = _pair_keys(local_a, local_b, folds)
    scores = np.full(len(indices), np.nan, dtype=np.float64)

    for key in sorted(set(keys)):
        test_local = np.asarray([candidate == key for candidate in keys])
        held_out = set(key)
        train_local = np.asarray(
            [folds[str(a)] not in held_out and folds[str(b)] not in held_out
             for a, b in zip(local_a, local_b)]
        )
        if not np.any(train_local):
            raise ValueError(f"no inner training pairs remain for held-out folds {key}")
        scores[test_local] = _train_predict(
            X[indices[train_local]], y[indices[train_local]],
            X[indices[test_local]], config,
        )
    if not np.isfinite(scores).all():
        raise RuntimeError("inner cross-fit left candidate pairs unscored")
    return scores


def _select_threshold(
    scores: np.ndarray,
    y: np.ndarray,
    thresholds: list[float],
    missing_gold: int,
) -> tuple[float, float]:
    best_threshold = float(thresholds[0])
    best_f1 = -1.0
    truth = y.astype(bool)
    for threshold in thresholds:
        predicted = scores >= threshold
        tp = int(np.sum(truth & predicted))
        fp = int(np.sum(~truth & predicted))
        fn = int(np.sum(truth & ~predicted)) + int(missing_gold)
        denom = 2 * tp + fp + fn
        f1 = 2 * tp / denom if denom else 0.0
        if f1 > best_f1:
            best_threshold = float(threshold)
            best_f1 = float(f1)
    return best_threshold, best_f1


def recompute(spec: DatasetSpec, num_boost_round: int) -> dict[str, Any]:
    (
        summary,
        rows,
        X,
        y,
        _legacy_groups,
        _legacy_scores,
        pairs,
        gold_pairs,
        group_fn,
        seed,
    ) = _load_run(spec)
    thresholds = sorted(float(value) for value in summary["thresholds"])
    config = LearnedFilterConfig(num_boost_round=num_boost_round)
    group_a = np.asarray([group_fn(a) for a, _ in pairs])
    group_b = np.asarray([group_fn(b) for _, b in pairs])
    all_groups = np.asarray(sorted(set(group_a.tolist()) | set(group_b.tolist())))
    outer_folds = _fold_map(all_groups, int(summary["n_folds"]), seed)
    keys = _pair_keys(group_a, group_b, outer_folds)
    gold_count_by_group = Counter(group_fn(pair.id_a) for pair in gold_pairs)

    scores = np.full(len(y), np.nan, dtype=np.float64)
    decisions = np.zeros(len(y), dtype=bool)
    row_thresholds = np.full(len(y), np.nan, dtype=np.float64)
    key_ids = np.full(len(y), -1, dtype=np.int32)
    key_summaries: list[dict[str, Any]] = []

    for key_id, key in enumerate(sorted(set(keys))):
        held_out = set(key)
        test = np.asarray([candidate == key for candidate in keys])
        train = np.asarray(
            [outer_folds[str(a)] not in held_out
             and outer_folds[str(b)] not in held_out
             for a, b in zip(group_a, group_b)]
        )
        allowed_groups = {
            group for group, fold in outer_folds.items() if fold not in held_out
        }
        inner_scores = _endpoint_crossfit_scores(
            X, y, group_a, group_b, allowed_groups,
            max(2, int(summary["n_folds"]) - 1), seed + 1000 + key_id,
            config,
        )
        train_indices = np.flatnonzero(train)
        if len(inner_scores) != len(train_indices):
            raise RuntimeError("inner scores do not match the outer training pairs")
        total_train_gold = sum(gold_count_by_group[group] for group in allowed_groups)
        missing_train_gold = max(0, int(total_train_gold - int(y[train].sum())))
        threshold, inner_f1 = _select_threshold(
            inner_scores, y[train], thresholds, missing_train_gold
        )
        scores[test] = _train_predict(X[train], y[train], X[test], config)
        decisions[test] = scores[test] >= threshold
        row_thresholds[test] = threshold
        key_ids[test] = key_id
        train_records = set(group_a[train].tolist()) | set(group_b[train].tolist())
        test_records = set(group_a[test].tolist()) | set(group_b[test].tolist())
        overlap = train_records & test_records
        if overlap:
            raise RuntimeError(f"record leakage for outer key {key}: {sorted(overlap)[:3]}")
        key_summaries.append(
            {
                "outer_key": list(key),
                "n_train_pairs": int(np.sum(train)),
                "n_test_pairs": int(np.sum(test)),
                "n_train_records": len(train_records),
                "n_test_records": len(test_records),
                "record_overlap": 0,
                "threshold": threshold,
                "inner_f1": inner_f1,
            }
        )

    if not np.isfinite(scores).all() or np.any(key_ids < 0):
        raise RuntimeError("outer cross-fit left candidate pairs unscored")
    metrics = _pair_metrics(pairs, decisions, gold_pairs, seed)
    result = {
        "protocol": (
            "five record folds; each endpoint-fold combination is scored by a "
            "model trained on pairs containing neither held-out endpoint fold; "
            "thresholds use an inner endpoint-disjoint cross-fit"
        ),
        "selection_objective": "pooled inner pair F1 including missed gold pairs",
        "record_folds": int(summary["n_folds"]),
        "threshold_grid": thresholds,
        "threshold_median": float(np.median([row["threshold"] for row in key_summaries])),
        "threshold_range": [
            float(min(row["threshold"] for row in key_summaries)),
            float(max(row["threshold"] for row in key_summaries)),
        ],
        "outer_keys": key_summaries,
        "m5_only": metrics,
    }
    run_dir = Path(spec.run_dir)
    with (run_dir / "endpoint_disjoint_predictions.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for row, score, threshold, selected, key_id in zip(
            rows, scores, row_thresholds, decisions, key_ids
        ):
            key = key_summaries[int(key_id)]["outer_key"]
            handle.write(
                json.dumps(
                    {
                        "a": row["a"],
                        "b": row["b"],
                        "p_oof": float(score),
                        "outer_key": key,
                        "threshold": float(threshold),
                        "predicted": bool(selected),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    summary["endpoint_disjoint_cv"] = result
    (run_dir / "sweep_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[endpoint-cv] {spec.name}: P={metrics['precision']:.3f} "
        f"R={metrics['recall']:.3f} F1={metrics['f1']:.3f}; "
        f"outer keys={len(key_summaries)}, maximum record overlap=0"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets", default=",".join(spec.name for spec in SUPPORTED)
    )
    parser.add_argument("--num-boost-round", type=int, default=300)
    parser.add_argument("--output", default="runs/endpoint_disjoint_m5_summary.json")
    args = parser.parse_args()
    requested = {value.strip() for value in args.datasets.split(",") if value.strip()}
    by_name = {spec.name: spec for spec in SUPPORTED}
    unknown = requested - set(by_name)
    if unknown:
        raise SystemExit(f"unsupported datasets: {sorted(unknown)}")
    output_path = Path(args.output)
    output: dict[str, Any] = {}
    for spec in SUPPORTED:
        if spec.name in requested:
            output[spec.name] = recompute(spec, args.num_boost_round)
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[endpoint-cv] wrote {output_path}")


if __name__ == "__main__":
    main()
