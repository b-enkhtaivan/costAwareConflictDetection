"""Train M5 in-domain on WikiContradict and report Pareto.

Reuses:
- candidate_gen: topk from configs/baseline_wikicontradict.yaml.
- NLI features: runs/m5_nli_features_wiki/nli_features.jsonl (GPU-extracted).
- LLM judge cache: runs/baseline_wikicontradict/judge_0_openai4.1-mini.jsonl.

Pipeline mirrors train_m5_v1.py but on the WikiContradict 952-pair set,
A legacy one-endpoint GroupKFold score, threshold sweep, and M5-to-LLM
diagnostics.  The paper's primary record-disjoint scores are produced from the
cached features by ``recompute_endpoint_disjoint_m5``.

Output: runs/m5_wiki/{features.jsonl, oof_predictions.jsonl, sweep_summary.json,
                     feature_importance.json, lgbm.txt}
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
    _load_judge_cache,
    _summary_at_threshold,
)
from bigdata2026.scripts.train_m5_v1 import (
    _load_full_nli_cache,
    _build_features_full,
)


def _wiki_group(record_id: str) -> str:
    """Legacy one-endpoint group key retained for artifact compatibility.

    WikiContradict ids look like ``wc:<article_slug>:<idx>``. Keep all pairs
    Top-k pairs may cross articles, so this key alone does not prevent endpoint
    sharing and is not used for the primary paper result.
    """
    parts = record_id.split(":")
    if len(parts) >= 3 and parts[0] == "wc":
        return parts[1]
    return record_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline_wikicontradict.yaml")
    ap.add_argument(
        "--nli-cache-full",
        default="runs/m5_nli_features_wiki/nli_features.jsonl",
    )
    ap.add_argument(
        "--judge-cache",
        default="runs/baseline_wikicontradict/judge_0_openai4.1-mini.jsonl",
    )
    ap.add_argument("--output-dir", default="runs/m5_wiki")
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
        print(f"[m5-wiki] dropping features (zeroed): {sorted(drop)}")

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
    judge_cache = _load_judge_cache(Path(args.judge_cache))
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
    # Legacy diagnostic only; primary evaluation cross-fits both endpoints.
    groups = np.array([_wiki_group(a) for a, _ in pairs])
    n_pos = int(y.sum())
    n_groups = len(set(groups.tolist()))
    print(
        f"[m5-wiki] {len(pairs)} pairs, {n_pos} positives "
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
        (a, b) for (a, b) in pairs if judge_cache.get(frozenset({a, b}), False)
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
    print(f"[m5-wiki] wrote {out_dir / 'sweep_summary.json'}")


if __name__ == "__main__":
    main()
