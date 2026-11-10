"""Train M5 in-domain on CONFLICTS and report pair- and instance-level F1.

CONFLICTS (Cattan et al. 2025; arXiv 2506.08500) is annotated at the
instance level: each query has 5-20 retrieved passages and one of five
``conflict_type`` labels. We treat the three conflict types as positive
instances (182) and the remaining two (No conflict, Complementary) as
negative instances (276).

For pair-level training we use **weak labels**: every within-instance
passage pair from a positive instance is treated as positive; pairs from
negative instances are negative. This is consistent with how M5 is trained
on WikiContradict / ContraDoc but is intentionally noisy at the pair level
(typically only one or two pairs per positive instance carry the actual
contradiction).

The reported headline metric is the **instance-level** F1 obtained by
max-pooling per-instance predicted M5 scores and thresholding. This matches
how a RAG corpus-maintenance system would actually use the detector.

Outputs in ``runs/m5_conflicts/`` (mirrors train_m5_wiki.py)::

    features.jsonl       (per-pair features + p_oof + label + group)
    oof_predictions.jsonl (id_a, id_b, p_oof)
    sweep_summary.json   (pair- and instance-level F1 over thresholds)
    feature_importance.json
    lgbm.txt             (LightGBM model fit on all data)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from bigdata2026.metrics import bootstrap_f1_ci, detection_scores
from bigdata2026.runner import _embed, _load_dataset
from bigdata2026.schemas import ContradictionPair, RunConfig
from bigdata2026.stages import candidate_gen
from bigdata2026.stages.learned_filter import (
    LearnedFilter,
    LearnedFilterConfig,
)

from bigdata2026.scripts.train_m5 import (
    FEATURE_NAMES,
    _cos_sims,
    _summary_at_threshold,
)
from bigdata2026.scripts.train_m5_v1 import (
    _load_full_nli_cache,
    _build_features_full,
)


def _conflicts_group(record_id: str) -> str:
    """Group key for GroupKFold: cluster pairs by query/instance.

    CONFLICTS record ids look like ``cf:<instance_idx>:p<passage_idx>``.
    Grouping by ``cf:<instance_idx>`` keeps all passages from the same
    query in the same fold so the learned filter cannot memorize per-query
    wording.
    """
    parts = record_id.split(":")
    if len(parts) >= 2 and parts[0] == "cf":
        return f"cf:{parts[1]}"
    return record_id


def _instance_level_metrics(
    pairs: list[tuple[str, str]],
    oof: np.ndarray,
    records_by_id: dict,
    tau: float,
    seed: int = 0,
) -> dict[str, Any]:
    """Aggregate per-pair scores to per-instance binary predictions.

    For each instance, the predicted score is the max p_oof over all pairs
    of that instance; an instance is flagged as conflict when the max
    exceeds ``tau``. Gold is ``meta["is_positive_instance"]``.
    """
    inst_pred: dict[str, float] = {}
    inst_gold: dict[str, int] = {}
    for (a, b), p in zip(pairs, oof):
        inst = str(records_by_id[a].meta.get("instance_id"))
        inst_pred[inst] = max(inst_pred.get(inst, 0.0), float(p))
        if inst not in inst_gold:
            inst_gold[inst] = int(bool(records_by_id[a].meta.get("is_positive_instance")))
    # also seed instances that have no pairs (singletons) so we don't lose negatives
    for r in records_by_id.values():
        inst = str(r.meta.get("instance_id"))
        if inst not in inst_gold:
            inst_gold[inst] = int(bool(r.meta.get("is_positive_instance")))
        inst_pred.setdefault(inst, 0.0)

    insts = sorted(inst_gold.keys())
    y_true = np.array([inst_gold[i] for i in insts], dtype=np.int32)
    y_score = np.array([inst_pred[i] for i in insts], dtype=np.float32)
    y_pred = (y_score >= tau).astype(np.int32)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    # Bootstrap CI on instance-level F1.
    rng = np.random.default_rng(seed)
    f1s: list[float] = []
    n = len(insts)
    for _ in range(1000):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        tp_ = int(((yt == 1) & (yp == 1)).sum())
        fp_ = int(((yt == 0) & (yp == 1)).sum())
        fn_ = int(((yt == 1) & (yp == 0)).sum())
        p_ = tp_ / (tp_ + fp_) if (tp_ + fp_) > 0 else 0.0
        r_ = tp_ / (tp_ + fn_) if (tp_ + fn_) > 0 else 0.0
        f1s.append(2 * p_ * r_ / (p_ + r_) if (p_ + r_) > 0 else 0.0)
    lo, hi = float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))

    return {
        "threshold": tau,
        "n_instances": n,
        "n_positive": int(y_true.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": p,
        "recall": r,
        "f1": f1,
        "f1_ci95": [lo, hi],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline_conflicts.yaml")
    ap.add_argument(
        "--nli-cache-full",
        default="runs/m5_nli_features_conflicts/nli_features.jsonl",
    )
    ap.add_argument(
        "--judge-cache",
        default="runs/baseline_conflicts/judge_0_openai4.1-mini.jsonl",
        help="Optional LLM judge cache; missing entries are treated as not-judged.",
    )
    ap.add_argument("--output-dir", default="runs/m5_conflicts")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument(
        "--thresholds",
        default="0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9",
    )
    ap.add_argument("--num-boost-round", type=int, default=300)
    ap.add_argument(
        "--drop-features",
        default="",
        help="Comma-separated feature names to zero out (ablation).",
    )
    args = ap.parse_args()
    drop = {s.strip() for s in args.drop_features.split(",") if s.strip()}
    drop_idx = [i for i, n in enumerate(FEATURE_NAMES) if n in drop]
    if drop:
        print(f"[m5-conflicts] dropping features (zeroed): {sorted(drop)}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = RunConfig(**yaml.safe_load(f))

    dataset = _load_dataset(cfg.dataset)
    records_by_id = {r.id: r for r in dataset.records}
    gold_set = dataset.gold_set()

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

    nli_cache = _load_full_nli_cache(Path(args.nli_cache_full))
    judge_cache_path = Path(args.judge_cache)
    if judge_cache_path.exists():
        from bigdata2026.scripts.train_m5 import _load_judge_cache

        judge_cache = _load_judge_cache(judge_cache_path)
    else:
        judge_cache = {}
    cos_sims = _cos_sims(pairs, dataset.records, embeddings)

    X, missing = _build_features_full(records_by_id, pairs, nli_cache, cos_sims)
    if missing:
        print(f"[warn] {missing}/{len(pairs)} pairs missing NLI cache (0.0 fallback)")
    if drop_idx:
        X = X.copy()
        X[:, drop_idx] = 0.0

    y = np.array(
        [1 if frozenset({a, b}) in gold_set else 0 for a, b in pairs],
        dtype=np.float32,
    )
    groups = np.array([_conflicts_group(a) for a, _ in pairs])
    n_pos = int(y.sum())
    n_groups = len(set(groups.tolist()))
    print(
        f"[m5-conflicts] {len(pairs)} pairs, {n_pos} weak-positives "
        f"({n_pos / max(1, len(pairs)):.1%}), {n_groups} groups, features={X.shape[1]}"
    )
    if n_pos == 0:
        raise SystemExit(
            "no positives in candidate set; check group key / candidate_gen"
        )

    n_splits = max(2, min(args.n_folds, n_groups))
    lf = LearnedFilter(LearnedFilterConfig(num_boost_round=args.num_boost_round))
    oof = lf.cross_val_predict(X, y, groups, n_splits=n_splits)

    features_path = out_dir / "features.jsonl"
    with features_path.open("w", encoding="utf-8") as f:
        for (a, b), feat, label, grp, prob in zip(pairs, X, y, groups, oof):
            f.write(
                json.dumps(
                    {
                        "a": a,
                        "b": b,
                        "label": int(label),
                        "group": grp,
                        "judge_yes": judge_cache.get(frozenset({a, b}), None),
                        "features": {
                            name: float(val)
                            for name, val in zip(FEATURE_NAMES, feat.tolist())
                        },
                        "p_oof": float(prob),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    thresholds = [float(t.strip()) for t in args.thresholds.split(",")]
    sweep: list[dict[str, Any]] = []
    for tau in thresholds:
        s = _summary_at_threshold(
            tau, pairs, oof, judge_cache, dataset.gold_pairs, cfg.seed
        )
        # Add instance-level metrics computed via max-pool aggregation.
        s["instance_level"] = _instance_level_metrics(
            pairs, oof, records_by_id, tau, seed=cfg.seed
        )
        sweep.append(s)
        il = s["instance_level"]
        print(
            f"  tau={tau:.2f}  selected={s['n_selected']:5d}  "
            f"pair F1={s['m5_only']['f1']:.3f}  "
            f"inst F1={il['f1']:.3f} (P={il['precision']:.3f} R={il['recall']:.3f} "
            f"TP={il['tp']} FP={il['fp']} FN={il['fn']})"
        )

    # Train final model on all pairs for feature importance and persistence.
    lf_final = LearnedFilter(LearnedFilterConfig(num_boost_round=args.num_boost_round))
    lf_final.fit(X, y)
    assert lf_final.model is not None
    lf_final.model.save_model(str(out_dir / "lgbm.txt"))

    importances = dict(
        zip(
            FEATURE_NAMES,
            (
                float(v)
                for v in lf_final.model.feature_importance(importance_type="gain")
            ),
        )
    )
    (out_dir / "feature_importance.json").write_text(
        json.dumps(importances, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "oof_predictions.jsonl").write_text(
        "\n".join(
            json.dumps({"a": a, "b": b, "p_oof": float(p)}, ensure_ascii=False)
            for (a, b), p in zip(pairs, oof)
        ),
        encoding="utf-8",
    )

    (out_dir / "sweep_summary.json").write_text(
        json.dumps(
            {
                "config": args.config,
                "nli_cache_full": args.nli_cache_full,
                "judge_cache": args.judge_cache,
                "n_folds": n_splits,
                "n_pairs": len(pairs),
                "n_positives_pair_level": n_pos,
                "n_groups_instances": n_groups,
                "feature_names": FEATURE_NAMES,
                "thresholds": thresholds,
                "results": sweep,
                "feature_importance_gain": importances,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[m5-conflicts] wrote {out_dir / 'sweep_summary.json'}")


if __name__ == "__main__":
    main()
