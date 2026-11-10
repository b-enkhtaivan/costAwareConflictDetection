"""Train M5 in-domain on VitaminC and report scaling Pareto.

VitaminC is naturally paired (claim, evidence). We bypass the all-pairs
candidate_gen and use the row-level pairs from data/vitaminc.jsonl.
NLI features come from extract_nli_features_vitaminc.py. There is no LLM
judge cache here; we report M5-only P/R/F1 only (Fig.5 scaling story).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from bigdata2026.metrics import bootstrap_f1_ci, detection_scores
from bigdata2026.runner import _embed
from bigdata2026.schemas import ContradictionPair, Record
from bigdata2026.stages.learned_filter import LearnedFilter, LearnedFilterConfig
from bigdata2026.stages.learned_filter import _char_ngrams, _jaccard

from bigdata2026.scripts.train_m5 import FEATURE_NAMES
from bigdata2026.scripts.train_m5_v1 import _load_full_nli_cache


def _build(
    rows: list[dict[str, Any]],
    nli_cache: dict[frozenset[str], dict[str, dict[str, float]]],
    cos_sims: dict[frozenset[str], float],
) -> tuple[np.ndarray, list[tuple[str, str]], np.ndarray, np.ndarray]:
    pairs: list[tuple[str, str]] = []
    y: list[int] = []
    groups: list[str] = []
    feats: list[list[float]] = []
    miss = 0
    for r in rows:
        cid, eid = f"c:{r['id']}", f"e:{r['id']}"
        key = frozenset({cid, eid})
        if key not in nli_cache:
            miss += 1
            continue
        pairs.append((cid, eid))
        y.append(1 if str(r.get("label", "")).upper() == "REFUTES" else 0)
        groups.append(str(r.get("page", r["id"])))
        nli = nli_cache[key]
        cs = cos_sims.get(key, 0.0)
        la = float(len(r["claim"]))
        lb = float(len(r["evidence"]))
        feats.append(
            [
                nli["fwd"]["max"],
                nli["fwd"]["mean"],
                nli["fwd"]["topp"],
                nli["rev"]["max"],
                nli["rev"]["mean"],
                nli["rev"]["topp"],
                cs,
                la,
                lb,
                min(la, lb) / max(1.0, max(la, lb)),
                _jaccard(_char_ngrams(r["claim"]), _char_ngrams(r["evidence"])),
            ]
        )
    if miss:
        print(f"[m5-vc] {miss} rows missing NLI cache (skipped)")
    return (
        np.array(feats, dtype=np.float32),
        pairs,
        np.array(y, dtype=np.float32),
        np.array(groups),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/vitaminc.jsonl")
    ap.add_argument(
        "--nli-cache-full",
        default="runs/m5_nli_features_vitaminc/nli_features.jsonl",
    )
    ap.add_argument(
        "--embedding-model", default="intfloat/multilingual-e5-large"
    )
    ap.add_argument("--output-dir", default="runs/m5_vitaminc")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument(
        "--thresholds", default="0.05,0.1,0.2,0.3,0.5,0.7,0.9"
    )
    ap.add_argument("--num-boost-round", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    print(f"[m5-vc] {len(rows)} input rows")

    nli_cache = _load_full_nli_cache(Path(args.nli_cache_full))
    print(f"[m5-vc] {len(nli_cache)} pairs in NLI cache")

    # Build records for embedding (only rows present in cache).
    records: list[Record] = []
    for r in rows:
        cid, eid = f"c:{r['id']}", f"e:{r['id']}"
        if frozenset({cid, eid}) not in nli_cache:
            continue
        records.append(Record(id=cid, text=r["claim"], meta={}))
        records.append(Record(id=eid, text=r["evidence"], meta={}))
    print(f"[m5-vc] embedding {len(records)} records")
    embeddings = _embed(records, args.embedding_model, backend="local")
    id2vec = {r.id: embeddings[i] for i, r in enumerate(records)}

    cos_sims: dict[frozenset[str], float] = {}
    for r in rows:
        cid, eid = f"c:{r['id']}", f"e:{r['id']}"
        if cid in id2vec and eid in id2vec:
            va, vb = id2vec[cid], id2vec[eid]
            denom = float(np.linalg.norm(va) * np.linalg.norm(vb)) or 1.0
            cos_sims[frozenset({cid, eid})] = float(np.dot(va, vb) / denom)

    X, pairs, y, groups = _build(rows, nli_cache, cos_sims)
    n_pos = int(y.sum())
    n_groups = len(set(groups.tolist()))
    print(
        f"[m5-vc] {len(pairs)} pairs, {n_pos} positives "
        f"({n_pos / max(1, len(pairs)):.1%}), {n_groups} groups, "
        f"features={X.shape[1]}"
    )

    n_splits = max(2, min(args.n_folds, n_groups))
    lf = LearnedFilter(LearnedFilterConfig(num_boost_round=args.num_boost_round))
    oof = lf.cross_val_predict(X, y, groups, n_splits=n_splits)

    gold_pairs = [
        ContradictionPair(id_a=a, id_b=b, source="gold")
        for (a, b), label in zip(pairs, y.astype(int))
        if label == 1
    ]

    thresholds = [float(t.strip()) for t in args.thresholds.split(",")]
    sweep: list[dict[str, Any]] = []
    for tau in thresholds:
        selected = [(a, b) for (a, b), p in zip(pairs, oof) if p >= tau]
        pred = [
            ContradictionPair(id_a=a, id_b=b, source="m5") for a, b in selected
        ]
        s = detection_scores(pred, gold_pairs)
        lo, hi = bootstrap_f1_ci(pred, gold_pairs, seed=args.seed)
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
            f"  tau={tau:.2f}  selected={len(selected):6d}  "
            f"P={s.precision:.3f} R={s.recall:.3f} F1={s.f1:.3f}"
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
    # Dump per-pair features (compatible with failure_cases.py).
    text_by_id: dict[str, str] = {}
    for r in rows:
        text_by_id[f"c:{r['id']}"] = r.get("claim", "")
        text_by_id[f"e:{r['id']}"] = r.get("evidence", "")
    label_by_pair = {
        frozenset({a, b}): int(lbl)
        for (a, b), lbl in zip(pairs, y.astype(int))
    }
    with (out_dir / "features.jsonl").open("w", encoding="utf-8") as f:
        for (a, b), feat_vec, p in zip(pairs, X, oof):
            obj = {
                "a": a,
                "b": b,
                "text_a": text_by_id.get(a, ""),
                "text_b": text_by_id.get(b, ""),
                "label": label_by_pair.get(frozenset({a, b}), 0),
                "p_oof": float(p),
                "features": {
                    name: float(val) for name, val in zip(FEATURE_NAMES, feat_vec)
                },
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    (out_dir / "sweep_summary.json").write_text(
        json.dumps(
            {
                "input": args.input,
                "nli_cache_full": args.nli_cache_full,
                "n_folds": n_splits,
                "n_pairs": len(pairs),
                "n_positives": n_pos,
                "n_groups": n_groups,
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
    print(f"[m5-vc] wrote {out_dir / 'sweep_summary.json'}")


if __name__ == "__main__":
    main()
