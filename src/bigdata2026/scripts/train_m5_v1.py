"""M5 learned filter (v1): LightGBM with full bi-NLI feature set.

Differences vs v0 (``train_m5.py``):
- Loads the overnight-extracted full NLI feature cache
  ``runs/m5_nli_features/nli_features.jsonl`` which provides
  ``fwd/rev × {max, mean, topp}`` per pair.
- Populates all 11 features in ``learned_filter.build_features`` instead of
  zeroing fwd_mean/topp and the entire rev side.

Reuses the same pipeline: GroupKFold OOF on JQaRA-500, threshold sweep with
both M5-only and M5→LLM operating modes, cached LLM judge decisions from
``runs/sweep_m3_mdeberta/judge_shared.jsonl`` (no new LLM calls).

Outputs land under ``runs/m5_v1/``.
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
    FeatureVector,
    LearnedFilter,
    LearnedFilterConfig,
    _char_ngrams,
    _jaccard,
)

from bigdata2026.scripts.train_m5 import (
    FEATURE_NAMES,
    _cos_sims,
    _load_judge_cache,
    _pair_group,
    _summary_at_threshold,
)


def _load_full_nli_cache(
    path: Path,
) -> dict[frozenset[str], dict[str, dict[str, float]]]:
    """Load fwd/rev × {max,mean,topp} per pair, keyed by frozenset."""
    out: dict[frozenset[str], dict[str, dict[str, float]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = frozenset({rec["a"], rec["b"]})
        out[key] = {"fwd": rec.get("fwd", {}), "rev": rec.get("rev", {})}
    return out


def _build_features_full(
    records_by_id,
    pairs: list[tuple[str, str]],
    nli_cache: dict[frozenset[str], dict[str, dict[str, float]]],
    cos_sims: dict[tuple[str, str], float],
) -> tuple[np.ndarray, int]:
    rows = []
    missing = 0
    for pair in pairs:
        a, b = pair
        ra, rb = records_by_id[a], records_by_id[b]
        entry = nli_cache.get(frozenset({a, b}))
        if entry is None:
            missing += 1
            fwd = {}
            rev = {}
        else:
            fwd = entry.get("fwd", {})
            rev = entry.get("rev", {})
        la, lb = len(ra.text), len(rb.text)
        fv = FeatureVector(
            nli_fwd_max=float(fwd.get("max", 0.0)),
            nli_fwd_mean=float(fwd.get("mean", 0.0)),
            nli_fwd_topp=float(fwd.get("topp", 0.0)),
            nli_rev_max=float(rev.get("max", 0.0)),
            nli_rev_mean=float(rev.get("mean", 0.0)),
            nli_rev_topp=float(rev.get("topp", 0.0)),
            cos_sim=float(cos_sims.get(pair, 0.0)),
            len_a=float(la),
            len_b=float(lb),
            len_ratio=float(min(la, lb)) / float(max(la, lb)) if max(la, lb) > 0 else 0.0,
            ngram_jaccard=_jaccard(_char_ngrams(ra.text), _char_ngrams(rb.text)),
        )
        rows.append(fv.as_array())
    X = np.vstack(rows) if rows else np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
    return X, missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/proposed_m3_mdeberta.yaml")
    ap.add_argument(
        "--nli-cache-full",
        default="runs/m5_nli_features/nli_features.jsonl",
        help="Full fwd/rev × {max,mean,topp} cache from extract_nli_features.py.",
    )
    ap.add_argument(
        "--judge-cache",
        default="runs/sweep_m3_mdeberta/judge_shared.jsonl",
    )
    ap.add_argument("--output-dir", default="runs/m5_v1")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument(
        "--thresholds",
        default="0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9",
    )
    ap.add_argument("--num-boost-round", type=int, default=300)
    ap.add_argument(
        "--drop-features",
        default="",
        help=(
            "Comma-separated feature names to zero out before fitting "
            "(e.g. 'len_a,len_b,len_ratio,ngram_jaccard')."
        ),
    )
    args = ap.parse_args()
    drop = {s.strip() for s in args.drop_features.split(",") if s.strip()}
    drop_idx = [i for i, n in enumerate(FEATURE_NAMES) if n in drop]
    if drop:
        print(f"[m5-v1] dropping features (zeroed): {sorted(drop)}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = RunConfig(**raw)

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
    judge_cache = _load_judge_cache(Path(args.judge_cache))
    cos_sims = _cos_sims(pairs, dataset.records, embeddings)

    X, missing = _build_features_full(records_by_id, pairs, nli_cache, cos_sims)
    if missing:
        print(f"[warn] {missing}/{len(pairs)} pairs missing from NLI cache (0.0 fallback)")
    if drop_idx:
        X = X.copy()
        X[:, drop_idx] = 0.0

    y = np.array(
        [1 if frozenset({a, b}) in gold_set else 0 for a, b in pairs],
        dtype=np.float32,
    )
    groups = np.array([_pair_group(a, b) for a, b in pairs])
    n_pos = int(y.sum())
    n_groups = len(set(groups.tolist()))
    print(
        f"[m5-v1] {len(pairs)} pairs, {n_pos} positives "
        f"({n_pos / len(pairs):.1%}), {n_groups} groups, features={X.shape[1]}"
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
        sweep.append(s)
        print(
            f"  tau={tau:.2f}  selected={s['n_selected']:4d}  "
            f"M5-only F1={s['m5_only']['f1']:.3f} "
            f"(P={s['m5_only']['precision']:.3f} "
            f"R={s['m5_only']['recall']:.3f})  "
            f"M5->LLM F1={s['m5_to_llm']['f1']:.3f} "
            f"(calls={s['m5_to_llm']['n_llm_calls']}, "
            f"uncached={s['n_uncached_for_llm']})"
        )

    baseline_pairs = [
        (a, b)
        for (a, b) in pairs
        if judge_cache.get(frozenset({a, b}), False)
    ]
    baseline_predicted = [
        ContradictionPair(id_a=a, id_b=b, source="baseline") for a, b in baseline_pairs
    ]
    baseline_scores = detection_scores(baseline_predicted, dataset.gold_pairs)
    base_lo, base_hi = bootstrap_f1_ci(
        baseline_predicted, dataset.gold_pairs, seed=cfg.seed
    )
    baseline = {
        "n_candidates": len(pairs),
        "n_llm_calls": len(pairs),
        "n_predicted": len(baseline_predicted),
        "precision": baseline_scores.precision,
        "recall": baseline_scores.recall,
        "f1": baseline_scores.f1,
        "f1_ci95": [base_lo, base_hi],
    }
    print(
        f"[baseline sim->LLM] P={baseline['precision']:.3f} "
        f"R={baseline['recall']:.3f} F1={baseline['f1']:.3f} "
        f"(calls={baseline['n_llm_calls']})"
    )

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
                "n_positives": n_pos,
                "n_groups": n_groups,
                "feature_names": FEATURE_NAMES,
                "thresholds": thresholds,
                "results": sweep,
                "baseline_sim_to_llm": baseline,
                "feature_importance_gain": importances,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[m5-v1] wrote {out_dir / 'sweep_summary.json'}")


if __name__ == "__main__":
    main()
