"""M5 learned filter (v0): LightGBM over NLI + cosine + length + n-gram features.

Goal
----
Demonstrate that a learned filter dominates the single-θ NLI threshold on the
cost-quality Pareto for JQaRA-500. This is the v0 evidence for Fig.4.

Pipeline
--------
1. Load JQaRA-500 + Top-k (k=5) candidate pairs (matches the existing sweeps).
2. Embed records with multilingual-e5-large to recover cosine similarity per pair.
3. Reuse cached **bi-mDeBERTa-v3-xnli** NLI scores from
   ``runs/sweep_m3_mdeberta/nli_scores.jsonl``.
4. Reuse cached LLM judge decisions from
   ``runs/sweep_m3_mdeberta/judge_shared.jsonl`` (no new LLM calls).
5. Build a 6-feature matrix:
   ``[nli_bi_max, cos_sim, len_a, len_b, len_ratio, ngram_jaccard]``.
6. Label pairs against the JQaRA gold set, group by ``orig_id``
   (so perturbation clusters never leak between folds), and run GroupKFold(5)
   OOF predictions with LightGBM.
7. Sweep an M5 probability threshold τ and report two operating modes per τ:
     (a) **M5-only**: positives = pairs with p_oof ≥ τ (no LLM).
     (b) **M5 → LLM**: positives = subset of (a) that the cached judge marked yes.
   For each, write precision / recall / F1, n_predicted, n_llm_calls
   (== |selected| in mode (b)), and bootstrap 95% CI.
8. Train a final LightGBM model on the full data and persist to
   ``runs/m5_v0/lgbm.txt`` for reuse by the runner.

Outputs land under ``runs/m5_v0/``:
  - ``features.jsonl`` — per-pair features + label + group + judge decision.
  - ``oof_predictions.jsonl`` — per-pair OOF probability.
  - ``sweep_summary.json`` — full Pareto sweep with both operating modes.
  - ``feature_importance.json`` — LightGBM gain importances.
  - ``lgbm.txt`` — trained final model.

Re-running is safe (deterministic seeds; the script overwrites its outputs).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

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

import yaml


def _load_nli_cache(path: Path) -> dict[tuple[str, str], float]:
    scores: dict[tuple[str, str], float] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        scores[(rec["a"], rec["b"])] = float(rec["score"])
    return scores


def _load_judge_cache(path: Path) -> dict[frozenset[str], bool]:
    decisions: dict[frozenset[str], bool] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = frozenset({rec["a"], rec["b"]})
        # If both yes/no exist for the same pair across seedings, prefer the
        # explicit boolean; ignore entries flagged as errors.
        if rec.get("error"):
            decisions.setdefault(key, False)
            continue
        decisions[key] = bool(rec["yes"])
    return decisions


def _pair_group(id_a: str, id_b: str) -> str:
    """Group key for GroupKFold: keep perturbation clusters together.

    JQaRA-500 ids are ``o:<orig_id>`` and ``p:<orig_id>``. A positive pair is
    ``(p:X, o:X)``; negatives are ``(p:X, o:Y)`` or ``(o:X, o:Y)``. Using the
    perturbed side's stripped id (else min(stripped_a, stripped_b)) keeps a
    perturbation cluster — and therefore the positive plus its hard negatives —
    inside a single fold, preventing leakage of perturbation patterns into the
    val set.
    """
    def _strip(x: str) -> str:
        return x.split(":", 1)[1] if ":" in x else x

    is_p_a = id_a.startswith("p:")
    is_p_b = id_b.startswith("p:")
    if is_p_a and not is_p_b:
        return _strip(id_a)
    if is_p_b and not is_p_a:
        return _strip(id_b)
    # both perturbed or both original: deterministic min for stability
    sa, sb = sorted((_strip(id_a), _strip(id_b)))
    return f"{sa}|{sb}"


def _cos_sims(
    pairs: list[tuple[str, str]],
    records,
    embeddings: np.ndarray,
) -> dict[tuple[str, str], float]:
    id_to_idx = {r.id: i for i, r in enumerate(records)}
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    unit = embeddings / norms
    out: dict[tuple[str, str], float] = {}
    for a, b in pairs:
        v = float(unit[id_to_idx[a]] @ unit[id_to_idx[b]])
        out[(a, b)] = v
    return out


def _build_features(
    records_by_id,
    pairs: list[tuple[str, str]],
    nli_scores: dict[tuple[str, str], float],
    cos_sims: dict[tuple[str, str], float],
) -> np.ndarray:
    """Build the 6-feature matrix used for the v0 M5 run.

    NLI fwd_mean / fwd_topp / rev_* are left at 0.0 because the v0 NLI cache
    only stores the bi-max aggregate. ``extract_nli_features.py`` (to be added)
    will populate the rest from a single overnight pass.
    """
    rows = []
    for pair in pairs:
        a, b = pair
        ra, rb = records_by_id[a], records_by_id[b]
        la, lb = len(ra.text), len(rb.text)
        fv = FeatureVector(
            nli_fwd_max=float(nli_scores.get(pair, 0.0)),
            cos_sim=float(cos_sims.get(pair, 0.0)),
            len_a=float(la),
            len_b=float(lb),
            len_ratio=float(min(la, lb)) / float(max(la, lb)) if max(la, lb) > 0 else 0.0,
            ngram_jaccard=_jaccard(_char_ngrams(ra.text), _char_ngrams(rb.text)),
        )
        rows.append(fv.as_array())
    return np.vstack(rows) if rows else np.zeros((0, 11), dtype=np.float32)


FEATURE_NAMES = [
    "nli_fwd_max",
    "nli_fwd_mean",
    "nli_fwd_topp",
    "nli_rev_max",
    "nli_rev_mean",
    "nli_rev_topp",
    "cos_sim",
    "len_a",
    "len_b",
    "len_ratio",
    "ngram_jaccard",
]


def _summary_at_threshold(
    tau: float,
    pairs: list[tuple[str, str]],
    oof: np.ndarray,
    judge_cache: dict[frozenset[str], bool],
    gold_pairs: list[ContradictionPair],
    seed: int,
) -> dict[str, Any]:
    selected_idx = [i for i, p in enumerate(oof) if p >= tau]
    selected_pairs = [pairs[i] for i in selected_idx]

    # (a) M5-only
    m5_predicted = [
        ContradictionPair(id_a=a, id_b=b, source="m5") for a, b in selected_pairs
    ]
    m5_scores = detection_scores(m5_predicted, gold_pairs)
    m5_lo, m5_hi = bootstrap_f1_ci(m5_predicted, gold_pairs, seed=seed)

    # (b) M5 -> LLM (cache only)
    cascaded_pairs = [
        (a, b)
        for (a, b) in selected_pairs
        if judge_cache.get(frozenset({a, b}), False)
    ]
    n_uncached = sum(
        1 for (a, b) in selected_pairs if frozenset({a, b}) not in judge_cache
    )
    cascaded_predicted = [
        ContradictionPair(id_a=a, id_b=b, source="m5_llm") for a, b in cascaded_pairs
    ]
    cas_scores = detection_scores(cascaded_predicted, gold_pairs)
    cas_lo, cas_hi = bootstrap_f1_ci(cascaded_predicted, gold_pairs, seed=seed)

    return {
        "threshold": tau,
        "n_selected": len(selected_pairs),
        "n_uncached_for_llm": n_uncached,
        "m5_only": {
            "n_predicted": len(m5_predicted),
            "precision": m5_scores.precision,
            "recall": m5_scores.recall,
            "f1": m5_scores.f1,
            "f1_ci95": [m5_lo, m5_hi],
        },
        "m5_to_llm": {
            "n_predicted": len(cascaded_predicted),
            "n_llm_calls": len(selected_pairs),
            "precision": cas_scores.precision,
            "recall": cas_scores.recall,
            "f1": cas_scores.f1,
            "f1_ci95": [cas_lo, cas_hi],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        default="configs/proposed_m3_mdeberta.yaml",
        help="Run config (dataset / candidate_gen reused; nli_filter ignored).",
    )
    ap.add_argument(
        "--nli-cache",
        default="runs/sweep_m3_mdeberta/nli_scores.jsonl",
        help="Cached NLI bi-max scores per pair.",
    )
    ap.add_argument(
        "--judge-cache",
        default="runs/sweep_m3_mdeberta/judge_shared.jsonl",
        help="Cached LLM judge decisions per pair.",
    )
    ap.add_argument("--output-dir", default="runs/m5_v0")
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
            "(e.g. 'len_a,len_b,len_ratio,ngram_jaccard'). Used for ablations."
        ),
    )
    args = ap.parse_args()
    drop = {s.strip() for s in args.drop_features.split(",") if s.strip()}
    drop_idx = [i for i, n in enumerate(FEATURE_NAMES) if n in drop]
    if drop:
        print(f"[m5] dropping features (zeroed): {sorted(drop)}")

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

    nli_scores = _load_nli_cache(Path(args.nli_cache))
    # nli cache stores tuples in the same orientation as the sweep generated them
    # but our candidate_gen yields frozenset pairs; align by trying both orders.
    nli_aligned: dict[tuple[str, str], float] = {}
    for pair in pairs:
        if pair in nli_scores:
            nli_aligned[pair] = nli_scores[pair]
        elif (pair[1], pair[0]) in nli_scores:
            nli_aligned[pair] = nli_scores[(pair[1], pair[0])]
    if len(nli_aligned) < len(pairs):
        missing = len(pairs) - len(nli_aligned)
        print(
            f"[warn] {missing} pairs missing from NLI cache; using 0.0 as fallback"
        )

    judge_cache = _load_judge_cache(Path(args.judge_cache))
    cos_sims = _cos_sims(pairs, dataset.records, embeddings)

    X = _build_features(records_by_id, pairs, nli_aligned, cos_sims)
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
        f"[m5] {len(pairs)} pairs, {n_pos} positives ({n_pos / len(pairs):.1%}), "
        f"{n_groups} groups, features={X.shape[1]}"
    )

    n_splits = max(2, min(args.n_folds, n_groups))
    lf = LearnedFilter(
        LearnedFilterConfig(num_boost_round=args.num_boost_round)
    )
    oof = lf.cross_val_predict(X, y, groups, n_splits=n_splits)

    # Persist per-pair features + OOF predictions.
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

    # Sweep threshold.
    thresholds = [float(t.strip()) for t in args.thresholds.split(",")]
    sweep: list[dict[str, Any]] = []
    for tau in thresholds:
        s = _summary_at_threshold(tau, pairs, oof, judge_cache, dataset.gold_pairs, cfg.seed)
        sweep.append(s)
        print(
            f"  tau={tau:.2f}  selected={s['n_selected']:4d}  "
            f"M5-only F1={s['m5_only']['f1']:.3f} (P={s['m5_only']['precision']:.3f} "
            f"R={s['m5_only']['recall']:.3f})  "
            f"M5->LLM F1={s['m5_to_llm']['f1']:.3f} "
            f"(calls={s['m5_to_llm']['n_llm_calls']}, "
            f"uncached={s['n_uncached_for_llm']})"
        )

    # Baseline: full sim->LLM (every candidate gets a judge decision).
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

    # Train final model on all data.
    lf_final = LearnedFilter(
        LearnedFilterConfig(num_boost_round=args.num_boost_round)
    )
    lf_final.fit(X, y)
    assert lf_final.model is not None
    lf_final.model.save_model(str(out_dir / "lgbm.txt"))

    importances = dict(
        zip(
            FEATURE_NAMES,
            (float(v) for v in lf_final.model.feature_importance(importance_type="gain")),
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
                "nli_cache": args.nli_cache,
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
    print(f"[m5] wrote {out_dir / 'sweep_summary.json'}")


if __name__ == "__main__":
    main()
