"""Recompute nested-threshold M5 decisions from cached pair features.

The original sweep selected one threshold after inspecting all outer-fold OOF
labels.  This script keeps the cached outer OOF probabilities, but selects a
separate threshold for each outer fold using a fresh four-fold GroupKFold on
that outer fold's training partition.  It never reruns NLI, embeddings, or an
LLM/API call.

This ordinary grouped protocol is appropriate when each candidate belongs to
one natural group (VitaminC and CONFLICTS).  Top-k candidates can connect two
groups and must instead use ``recompute_endpoint_disjoint_m5``.

Each run gains:

* ``nested_oof_predictions.jsonl`` -- outer OOF score, fold-specific threshold,
  and the resulting held-out decision for every candidate pair;
* ``nested_cv`` in ``sweep_summary.json`` -- protocol, thresholds, and pooled
  held-out metrics used by the paper.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from bigdata2026.metrics import bootstrap_f1_ci, detection_scores
from bigdata2026.runner import _load_dataset
from bigdata2026.schemas import ContradictionPair, RunConfig
from bigdata2026.stages.learned_filter import (
    LearnedFilterConfig,
    group_max_f1,
    nested_group_threshold_predictions,
    pair_f1_with_missing_gold,
)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    run_dir: str
    level: str
    config: str | None = None


SPECS = (
    DatasetSpec("wiki", "runs/m5_wiki", "pair", "configs/baseline_wikicontradict.yaml"),
    DatasetSpec("wiki_k10", "runs/m5_wiki_k10", "pair", "configs/baseline_wikicontradict_k10.yaml"),
    DatasetSpec("wiki_debertaL", "runs/m5_wiki_debertaL", "pair", "configs/baseline_wikicontradict.yaml"),
    DatasetSpec("wiki_k10_debertaL", "runs/m5_wiki_k10_debertaL", "pair", "configs/baseline_wikicontradict_k10.yaml"),
    DatasetSpec("contradoc", "runs/m5_contradoc", "pair", "configs/baseline_contradoc.yaml"),
    DatasetSpec("contradoc_k20", "runs/m5_contradoc_k20", "pair", "configs/baseline_contradoc_k20.yaml"),
    DatasetSpec("vitaminc", "runs/m5_vitaminc", "pair"),
    DatasetSpec("conflicts", "runs/m5_conflicts", "pair", "configs/baseline_conflicts.yaml"),
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _group_from_record_id(record_id: str) -> str:
    parts = record_id.split(":")
    if len(parts) >= 3 and parts[0] == "wc":
        return parts[1]
    if len(parts) >= 4 and parts[0] == "cd":
        return parts[2]
    if len(parts) >= 2 and parts[0] == "cf":
        return f"cf:{parts[1]}"
    return record_id


def _vitaminc_metadata(path: Path) -> tuple[dict[str, str], list[ContradictionPair]]:
    group_by_id: dict[str, str] = {}
    gold: list[ContradictionPair] = []
    for row in _read_jsonl(path):
        rid = str(row["id"])
        group = str(row.get("page", rid))
        group_by_id[f"c:{rid}"] = group
        group_by_id[f"e:{rid}"] = group
        if str(row.get("label", "")).upper() == "REFUTES":
            gold.append(
                ContradictionPair(id_a=f"c:{rid}", id_b=f"e:{rid}", source="gold")
            )
    return group_by_id, gold


def _load_run(
    spec: DatasetSpec,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[tuple[str, str]],
    list[ContradictionPair],
    Callable[[str], str],
    int,
]:
    run_dir = Path(spec.run_dir)
    summary = json.loads((run_dir / "sweep_summary.json").read_text(encoding="utf-8"))
    rows = _read_jsonl(run_dir / "features.jsonl")
    feature_names = list(summary["feature_names"])
    X = np.asarray(
        [[float(row["features"][name]) for name in feature_names] for row in rows],
        dtype=np.float32,
    )
    y = np.asarray([int(row["label"]) for row in rows], dtype=np.int32)
    outer_scores = np.asarray([float(row["p_oof"]) for row in rows], dtype=np.float64)
    pairs = [(str(row["a"]), str(row["b"])) for row in rows]

    if spec.name == "vitaminc":
        group_by_id, gold_pairs = _vitaminc_metadata(Path(summary["input"]))
        group_fn = lambda record_id: group_by_id[record_id]
        groups = np.asarray([group_fn(a) for a, _ in pairs])
        seed = 0
    else:
        assert spec.config is not None
        with Path(spec.config).open("r", encoding="utf-8") as f:
            cfg = RunConfig(**yaml.safe_load(f))
        dataset = _load_dataset(cfg.dataset)
        gold_pairs = dataset.gold_pairs
        group_fn = _group_from_record_id
        groups = np.asarray(
            [str(row.get("group", group_fn(str(row["a"])))) for row in rows]
        )
        seed = int(cfg.seed)

    if not (len(X) == len(y) == len(groups) == len(outer_scores) == len(pairs)):
        raise ValueError(f"{spec.name}: inconsistent feature artifact lengths")
    return (
        summary,
        rows,
        X,
        y,
        groups,
        outer_scores,
        pairs,
        gold_pairs,
        group_fn,
        seed,
    )


def _instance_metrics(
    y: np.ndarray,
    decisions: np.ndarray,
    groups: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    unique_groups = np.unique(groups)
    y_true = np.asarray([np.any(y[groups == group] > 0) for group in unique_groups])
    y_pred = np.asarray([np.any(decisions[groups == group]) for group in unique_groups])
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0

    rng = np.random.default_rng(seed)
    f1s = np.empty(1000, dtype=np.float64)
    for resample in range(len(f1s)):
        idx = rng.integers(0, len(unique_groups), size=len(unique_groups))
        yt = y_true[idx]
        yp = y_pred[idx]
        tp_i = int(np.sum(yt & yp))
        fp_i = int(np.sum(~yt & yp))
        fn_i = int(np.sum(yt & ~yp))
        denom = 2 * tp_i + fp_i + fn_i
        f1s[resample] = 2 * tp_i / denom if denom else 0.0
    return {
        "n_instances": int(len(unique_groups)),
        "n_positive": int(np.sum(y_true)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f1_ci95": [float(np.quantile(f1s, 0.025)), float(np.quantile(f1s, 0.975))],
    }


def _pair_metrics(
    pairs: list[tuple[str, str]],
    decisions: np.ndarray,
    gold_pairs: list[ContradictionPair],
    seed: int,
) -> dict[str, Any]:
    predicted = [
        ContradictionPair(id_a=a, id_b=b, source="m5_nested")
        for (a, b), selected in zip(pairs, decisions)
        if selected
    ]
    score = detection_scores(predicted, gold_pairs)
    lo, hi = bootstrap_f1_ci(predicted, gold_pairs, seed=seed)
    return {
        "n_selected": len(predicted),
        "tp": score.tp,
        "fp": score.fp,
        "fn": score.fn,
        "precision": score.precision,
        "recall": score.recall,
        "f1": score.f1,
        "f1_ci95": [lo, hi],
    }


def recompute(spec: DatasetSpec, num_boost_round: int) -> dict[str, Any]:
    (
        summary,
        rows,
        X,
        y,
        groups,
        outer_scores,
        pairs,
        gold_pairs,
        group_fn,
        seed,
    ) = _load_run(spec)
    thresholds = sorted(float(value) for value in summary["thresholds"])
    gold_count_by_group = Counter(
        group_fn(pair.id_a) for pair in gold_pairs
    )
    if spec.level == "instance":
        metric = group_max_f1
    else:
        metric = partial(
            pair_f1_with_missing_gold,
            gold_positive_count_by_group=gold_count_by_group,
        )

    print(
        f"[nested] {spec.name}: {len(y)} pairs, {len(np.unique(groups))} groups, "
        f"outer={summary['n_folds']}, inner={int(summary['n_folds']) - 1}"
    )
    result = nested_group_threshold_predictions(
        X,
        y,
        groups,
        outer_scores,
        thresholds,
        LearnedFilterConfig(num_boost_round=num_boost_round),
        metric,
        n_splits=int(summary["n_folds"]),
        n_inner_splits=int(summary["n_folds"]) - 1,
    )

    pair_metrics = _pair_metrics(pairs, result.decisions, gold_pairs, seed)
    headline = (
        _instance_metrics(y, result.decisions, groups, seed)
        if spec.level == "instance"
        else pair_metrics
    )
    nested = {
        "protocol": "outer GroupKFold with threshold selected by inner GroupKFold",
        "selection_objective": f"mean inner-fold {spec.level}-level F1",
        "outer_folds": int(summary["n_folds"]),
        "inner_folds": int(summary["n_folds"]) - 1,
        "threshold_grid": thresholds,
        "fold_thresholds": list(result.fold_thresholds),
        "threshold_median": float(np.median(result.fold_thresholds)),
        "threshold_range": [
            float(min(result.fold_thresholds)),
            float(max(result.fold_thresholds)),
        ],
        "inner_mean_f1_by_outer_fold": list(result.inner_mean_f1),
        "inner_fold_f1_by_outer_fold": [list(values) for values in result.inner_fold_f1],
        "metric_level": spec.level,
        "m5_only": headline,
    }
    if spec.level == "instance":
        nested["pair_level"] = pair_metrics

    run_dir = Path(spec.run_dir)
    with (run_dir / "nested_oof_predictions.jsonl").open("w", encoding="utf-8") as f:
        for row, score, fold, selected in zip(
            rows, result.probabilities, result.outer_fold, result.decisions
        ):
            threshold = result.fold_thresholds[int(fold)]
            f.write(
                json.dumps(
                    {
                        "a": row["a"],
                        "b": row["b"],
                        "p_oof": float(score),
                        "outer_fold": int(fold),
                        "threshold": float(threshold),
                        "predicted": bool(selected),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    summary["nested_cv"] = nested

    # CONFLICTS also reports whether any pair flags the whole retrieved
    # instance.  Select that operating threshold on inner instance-level F1
    # rather than taking the best threshold from the evaluated OOF sweep.
    if spec.name == "conflicts":
        instance_result = nested_group_threshold_predictions(
            X,
            y,
            groups,
            outer_scores,
            thresholds,
            LearnedFilterConfig(num_boost_round=num_boost_round),
            group_max_f1,
            n_splits=int(summary["n_folds"]),
            n_inner_splits=int(summary["n_folds"]) - 1,
        )
        instance_headline = _instance_metrics(
            y, instance_result.decisions, groups, seed
        )
        nested_instance = {
            "protocol": (
                "outer GroupKFold with threshold selected by inner "
                "instance-level GroupKFold F1"
            ),
            "selection_objective": "mean inner-fold instance-level F1",
            "outer_folds": int(summary["n_folds"]),
            "inner_folds": int(summary["n_folds"]) - 1,
            "threshold_grid": thresholds,
            "fold_thresholds": list(instance_result.fold_thresholds),
            "threshold_median": float(np.median(instance_result.fold_thresholds)),
            "threshold_range": [
                float(min(instance_result.fold_thresholds)),
                float(max(instance_result.fold_thresholds)),
            ],
            "inner_mean_f1_by_outer_fold": list(instance_result.inner_mean_f1),
            "inner_fold_f1_by_outer_fold": [
                list(values) for values in instance_result.inner_fold_f1
            ],
            "m5_only": instance_headline,
        }
        summary["nested_instance_cv"] = nested_instance
        with (run_dir / "nested_instance_oof_predictions.jsonl").open(
            "w", encoding="utf-8"
        ) as f:
            for row, score, fold, selected in zip(
                rows,
                instance_result.probabilities,
                instance_result.outer_fold,
                instance_result.decisions,
            ):
                threshold = instance_result.fold_thresholds[int(fold)]
                f.write(
                    json.dumps(
                        {
                            "a": row["a"],
                            "b": row["b"],
                            "p_oof": float(score),
                            "outer_fold": int(fold),
                            "threshold": float(threshold),
                            "predicted": bool(selected),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        print(
            f"[nested-instance] conflicts: "
            f"thresholds={list(instance_result.fold_thresholds)}; "
            f"P={instance_headline['precision']:.3f} "
            f"R={instance_headline['recall']:.3f} "
            f"F1={instance_headline['f1']:.3f}"
        )
    (run_dir / "sweep_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[nested] {spec.name}: thresholds={list(result.fold_thresholds)}; "
        f"P={headline['precision']:.3f} R={headline['recall']:.3f} "
        f"F1={headline['f1']:.3f}"
    )
    return nested


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        default="vitaminc,conflicts",
        help="Comma-separated dataset keys.",
    )
    parser.add_argument("--num-boost-round", type=int, default=300)
    parser.add_argument("--output", default="runs/nested_m5_summary.json")
    args = parser.parse_args()

    requested = {name.strip() for name in args.datasets.split(",") if name.strip()}
    known = {spec.name for spec in SPECS}
    unknown = requested - known
    if unknown:
        raise SystemExit(f"unknown datasets: {sorted(unknown)}")
    output_path = Path(args.output)
    output: dict[str, Any] = (
        json.loads(output_path.read_text(encoding="utf-8"))
        if output_path.exists()
        else {}
    )
    for spec in SPECS:
        if spec.name in requested:
            output[spec.name] = recompute(spec, args.num_boost_round)
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[nested] wrote {args.output}")


if __name__ == "__main__":
    main()
