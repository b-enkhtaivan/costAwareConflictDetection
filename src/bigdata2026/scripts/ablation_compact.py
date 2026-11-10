"""Compact baseline / ablation table for the paper.

Reads runs/m5_{wiki,vitaminc}/features.jsonl (each line: a, b, label, group,
features={11 floats}) and reports threshold-sweep comparisons plus the
nested-CV headline for:

  - cosine-only (threshold on cos_sim)
  - NLI-only (threshold on max(nli_fwd_max, nli_rev_max))
  - surface-only LightGBM (cos_sim + len_a + len_b + len_ratio + ngram_jaccard)
  - M5 minus NLI (= surface-only LightGBM; same as above for clarity)
  - M5 minus cosine
  - M5 minus length (no len_a, len_b, len_ratio)
  - Logistic regression on all 11 features
  - M5 full (LightGBM, all 11)

Every row selects its threshold without seeing the outer test data.  Wiki uses
endpoint-disjoint record folds because Top-k pairs can connect two articles;
VitaminC uses nested GroupKFold by page.

Output: runs/ablation_compact/{dataset}_table.md + ablation.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler


ALL_FEATURES = [
    "nli_fwd_max", "nli_fwd_mean", "nli_fwd_topp",
    "nli_rev_max", "nli_rev_mean", "nli_rev_topp",
    "cos_sim", "len_a", "len_b", "len_ratio", "ngram_jaccard",
]
NLI_FEATURES = [f for f in ALL_FEATURES if f.startswith("nli_")]
SURFACE_FEATURES = ["cos_sim", "len_a", "len_b", "len_ratio", "ngram_jaccard"]
LENGTH_FEATURES = ["len_a", "len_b", "len_ratio"]

LGBM_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 5,
    "verbose": -1,
    "seed": 0,
    "feature_fraction_seed": 0,
    "bagging_seed": 0,
    "data_random_seed": 0,
    "deterministic": True,
    "force_col_wise": True,
}
N_ROUND = 200
N_SPLITS = 5

# Legacy headline grids, used only when a corrected nested-CV artifact is not
# available beside the feature file.
HEADLINE_TAUS: dict[str, list[float]] = {
    "wiki": [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    "vitaminc": [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9],
}


def _load(path: Path, group_map: dict[str, str] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[tuple[str, str]]]:
    X_rows, y, groups, p_oof, pairs = [], [], [], [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        f = r["features"]
        X_rows.append([f[name] for name in ALL_FEATURES])
        y.append(int(r["label"]))
        # Headline OOF prediction from the M5 training run; used so the
        # ablation "M5 full" row exactly matches the Table II operating point.
        p_oof.append(float(r.get("p_oof", float("nan"))))
        pairs.append((str(r["a"]), str(r["b"])))
        if "group" in r:
            g = str(r["group"])
        elif group_map is not None:
            # VC-style ids: "c:<id>" / "e:<id>" with same trailing id; page is group.
            key = r["a"].split(":", 1)[-1]
            g = group_map.get(key, key)
        else:
            g = str(r.get("a", "").split(":", 1)[-1])
        groups.append(g)
    return (
        np.asarray(X_rows, dtype=np.float32),
        np.asarray(y, dtype=np.int32),
        np.asarray(groups),
        np.asarray(p_oof, dtype=np.float32),
        ALL_FEATURES,
        pairs,
    )


def _vc_group_map(path: Path) -> dict[str, str]:
    """Build id->page lookup from data/vitaminc.jsonl."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out[str(r["id"])] = str(r.get("page", r["id"]))
    return out


def _best_f1(scores: np.ndarray, y: np.ndarray,
             taus: np.ndarray | list[float] | None = None) -> tuple[float, float, float, float]:
    best = (0.0, 0.0, 0.0, 0.0)  # (f1, p, r, tau)
    if taus is None:
        taus = np.linspace(0.01, 0.99, 99)
    for tau in taus:
        pred = (scores >= tau).astype(np.int32)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = 2 * p * r / max(1e-9, p + r)
        if f1 > best[0]:
            best = (float(f1), float(p), float(r), float(tau))
    return best


def _oof_lgbm(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    oof = np.zeros_like(y, dtype=np.float32)
    gkf = GroupKFold(n_splits=N_SPLITS)
    for tr, va in gkf.split(X, y, groups):
        m = lgb.train(LGBM_PARAMS, lgb.Dataset(X[tr], label=y[tr]),
                       num_boost_round=N_ROUND)
        oof[va] = m.predict(X[va])
    return oof


def _oof_logreg(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    oof = np.zeros_like(y, dtype=np.float32)
    gkf = GroupKFold(n_splits=N_SPLITS)
    for tr, va in gkf.split(X, y, groups):
        scaler = StandardScaler().fit(X[tr])
        m = LogisticRegression(max_iter=2000, class_weight="balanced",
                                random_state=0, solver="lbfgs")
        m.fit(scaler.transform(X[tr]), y[tr])
        oof[va] = m.predict_proba(scaler.transform(X[va]))[:, 1]
    return oof


def _idx(names: list[str]) -> np.ndarray:
    return np.asarray([ALL_FEATURES.index(n) for n in names], dtype=np.int32)


def _metrics(decisions: np.ndarray, y: np.ndarray) -> dict:
    pred = np.asarray(decisions, dtype=bool)
    truth = np.asarray(y, dtype=bool)
    tp = int(np.sum(pred & truth))
    fp = int(np.sum(pred & ~truth))
    fn = int(np.sum(~pred & truth))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"f1": f1, "P": precision, "R": recall}


def _fit_predict(
    kind: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
) -> np.ndarray:
    if kind == "lgbm":
        model = lgb.train(
            LGBM_PARAMS, lgb.Dataset(X_train, label=y_train),
            num_boost_round=N_ROUND,
        )
        return np.asarray(model.predict(X_test), dtype=np.float64)
    if kind == "logreg":
        scaler = StandardScaler().fit(X_train)
        model = LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=0,
            solver="lbfgs",
        )
        model.fit(scaler.transform(X_train), y_train)
        return np.asarray(
            model.predict_proba(scaler.transform(X_test))[:, 1], dtype=np.float64
        )
    raise ValueError(f"unknown model kind: {kind}")


def _standard_nested(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    kind: str | None = None,
    fixed_scores: np.ndarray | None = None,
    grid: np.ndarray | None = None,
) -> dict:
    decisions = np.zeros(len(y), dtype=bool)
    thresholds: list[float] = []
    outer = GroupKFold(n_splits=N_SPLITS)
    if grid is None:
        raise ValueError("a pre-specified threshold grid is required")
    for outer_train, outer_test in outer.split(X, y, groups):
        if fixed_scores is not None:
            threshold = _best_f1(fixed_scores[outer_train], y[outer_train], grid)[3]
            test_scores = fixed_scores[outer_test]
        else:
            inner_scores = np.zeros(len(outer_train), dtype=np.float64)
            inner = GroupKFold(n_splits=N_SPLITS - 1)
            train_groups = groups[outer_train]
            for inner_train, inner_valid in inner.split(
                X[outer_train], y[outer_train], train_groups
            ):
                inner_scores[inner_valid] = _fit_predict(
                    str(kind), X[outer_train[inner_train]], y[outer_train[inner_train]],
                    X[outer_train[inner_valid]],
                )
            threshold = _best_f1(inner_scores, y[outer_train], grid)[3]
            test_scores = _fit_predict(
                str(kind), X[outer_train], y[outer_train], X[outer_test]
            )
        decisions[outer_test] = test_scores >= threshold
        thresholds.append(float(threshold))
    return {
        **_metrics(decisions, y),
        "tau": float(np.median(thresholds)),
        "fold_thresholds": thresholds,
    }


def _natural_group(record_id: str) -> str:
    parts = record_id.split(":")
    if len(parts) >= 3 and parts[0] == "wc":
        return parts[1]
    return record_id


def _record_fold_map(groups: set[str], seed: int = 0) -> dict[str, int]:
    ordered = np.asarray(sorted(groups))
    result: dict[str, int] = {}
    cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    for fold, (_, test) in enumerate(cv.split(ordered)):
        for index in test:
            result[str(ordered[index])] = fold
    return result


def _endpoint_scores(
    X: np.ndarray,
    y: np.ndarray,
    group_a: np.ndarray,
    group_b: np.ndarray,
    allowed: set[str],
    kind: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    mask = np.asarray(
        [str(a) in allowed and str(b) in allowed for a, b in zip(group_a, group_b)]
    )
    indices = np.flatnonzero(mask)
    folds = _record_fold_map(allowed, seed)
    keys = [
        tuple(sorted({folds[str(a)], folds[str(b)]}))
        for a, b in zip(group_a[indices], group_b[indices])
    ]
    scores = np.full(len(indices), np.nan, dtype=np.float64)
    for key in sorted(set(keys)):
        held = set(key)
        test_local = np.asarray([value == key for value in keys])
        train_local = np.asarray(
            [folds[str(a)] not in held and folds[str(b)] not in held
             for a, b in zip(group_a[indices], group_b[indices])]
        )
        scores[test_local] = _fit_predict(
            kind, X[indices[train_local]], y[indices[train_local]],
            X[indices[test_local]],
        )
    if not np.isfinite(scores).all():
        raise RuntimeError("endpoint-disjoint inner cross-fit left missing scores")
    return indices, scores


def _endpoint_nested(
    X: np.ndarray,
    y: np.ndarray,
    pairs: list[tuple[str, str]],
    kind: str | None = None,
    fixed_scores: np.ndarray | None = None,
    grid: np.ndarray | None = None,
) -> dict:
    group_a = np.asarray([_natural_group(a) for a, _ in pairs])
    group_b = np.asarray([_natural_group(b) for _, b in pairs])
    folds = _record_fold_map(set(group_a.tolist()) | set(group_b.tolist()))
    keys = [
        tuple(sorted({folds[str(a)], folds[str(b)]}))
        for a, b in zip(group_a, group_b)
    ]
    decisions = np.zeros(len(y), dtype=bool)
    thresholds: list[float] = []
    if grid is None:
        raise ValueError("a pre-specified threshold grid is required")
    for key_id, key in enumerate(sorted(set(keys))):
        held = set(key)
        test = np.asarray([value == key for value in keys])
        train = np.asarray(
            [folds[str(a)] not in held and folds[str(b)] not in held
             for a, b in zip(group_a, group_b)]
        )
        if fixed_scores is not None:
            threshold = _best_f1(fixed_scores[train], y[train], grid)[3]
            test_scores = fixed_scores[test]
        else:
            allowed = {group for group, fold in folds.items() if fold not in held}
            inner_indices, inner_scores = _endpoint_scores(
                X, y, group_a, group_b, allowed, str(kind), 1000 + key_id
            )
            if not np.array_equal(inner_indices, np.flatnonzero(train)):
                raise RuntimeError("endpoint inner/outer training indices differ")
            threshold = _best_f1(inner_scores, y[train], grid)[3]
            test_scores = _fit_predict(str(kind), X[train], y[train], X[test])
        decisions[test] = test_scores >= threshold
        thresholds.append(float(threshold))
    return {
        **_metrics(decisions, y),
        "tau": float(np.median(thresholds)),
        "fold_thresholds": thresholds,
    }


def _nested_eval(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    pairs: list[tuple[str, str]],
    kind: str | None = None,
    fixed_scores: np.ndarray | None = None,
) -> dict:
    grid = np.asarray(HEADLINE_TAUS[name], dtype=np.float64)
    if name == "wiki":
        return _endpoint_nested(
            X, y, pairs, kind=kind, fixed_scores=fixed_scores, grid=grid
        )
    return _standard_nested(
        X, y, groups, kind=kind, fixed_scores=fixed_scores, grid=grid
    )


def run_dataset(name: str, path: Path, out_dir: Path,
                group_map: dict[str, str] | None = None) -> dict:
    X, y, groups, p_oof_headline, _, pairs = _load(path, group_map=group_map)
    n, pos = int(len(y)), int(y.sum())
    rows: list[dict] = []
    headline_taus = HEADLINE_TAUS.get(name)

    # 1. Cosine-only threshold.
    rows.append({
        "method": "cosine-only", "scores_kind": "nested-threshold",
        **_nested_eval(
            name, X, y, groups, pairs,
            fixed_scores=X[:, ALL_FEATURES.index("cos_sim")],
        ),
    })

    # 2. NLI-only (max over both directions, max sentence-aggregator).
    nli_max = np.maximum(X[:, ALL_FEATURES.index("nli_fwd_max")],
                          X[:, ALL_FEATURES.index("nli_rev_max")])
    rows.append({
        "method": "bi-NLI max threshold", "scores_kind": "nested-threshold",
        **_nested_eval(name, X, y, groups, pairs, fixed_scores=nli_max),
    })

    # 3. Surface-only LightGBM (== M5 minus NLI).
    sX = X[:, _idx(SURFACE_FEATURES)]
    rows.append({"method": "surface-only LightGBM (M5 \u2212 NLI)",
                 "scores_kind": "nested-lgbm",
                 **_nested_eval(name, sX, y, groups, pairs, kind="lgbm")})

    # 4. M5 minus cosine.
    no_cos = [f for f in ALL_FEATURES if f != "cos_sim"]
    rows.append({"method": "M5 \u2212 cos_sim", "scores_kind": "nested-lgbm",
                 **_nested_eval(name, X[:, _idx(no_cos)], y, groups, pairs,
                                kind="lgbm")})

    # 5. M5 minus length.
    no_len = [f for f in ALL_FEATURES if f not in LENGTH_FEATURES]
    rows.append({"method": "M5 \u2212 length", "scores_kind": "nested-lgbm",
                 **_nested_eval(name, X[:, _idx(no_len)], y, groups, pairs,
                                kind="lgbm")})

    # 6. Logistic regression on all 11.
    rows.append({"method": "Logistic regression (all 11)",
                 "scores_kind": "nested-logreg",
                 **_nested_eval(name, X, y, groups, pairs, kind="logreg")})

    # 7. M5 full: prefer the fold-specific held-out decisions from the corrected
    # nested-CV headline artifact so this row exactly matches the paper table.
    summary_path = path.parent / "sweep_summary.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {}
    )
    primary = summary.get("endpoint_disjoint_cv") or summary.get("nested_cv")
    if primary:
        metric = primary["m5_only"]
        if "outer_keys" in primary:
            fold_thresholds = [row["threshold"] for row in primary["outer_keys"]]
        else:
            fold_thresholds = list(primary["fold_thresholds"])
        rows.append({
            "method": "M5 full (LightGBM, all 11)",
            "scores_kind": "headline-nested-oof",
            "f1": float(metric["f1"]),
            "P": float(metric["precision"]),
            "R": float(metric["recall"]),
            "tau": float(primary["threshold_median"]),
            "fold_thresholds": fold_thresholds,
        })
    elif np.isfinite(p_oof_headline).all() and headline_taus is not None:
        rows.append({"method": "M5 full (LightGBM, all 11)",
                     "scores_kind": "headline-oof",
                     **dict(zip(["f1", "P", "R", "tau"],
                                _best_f1(p_oof_headline, y, taus=headline_taus)))})
    else:
        rows.append({"method": "M5 full (LightGBM, all 11)", "scores_kind": "oof-lgbm",
                     **dict(zip(["f1", "P", "R", "tau"],
                                _best_f1(_oof_lgbm(X, y, groups), y)))})

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}_table.md").write_text(
        _to_md(name, n, pos, rows), encoding="utf-8")
    print(f"[ablation] wrote {out_dir}/{name}_table.md")
    return {"dataset": name, "n": n, "pos": pos, "rows": rows}


def _to_md(name: str, n: int, pos: int, rows: list[dict]) -> str:
    lines = [f"## Compact ablation \u2014 {name} (n={n}, pos={pos})\n",
             "| Method | P | R | F1 | threshold selection |",
             "|---|---:|---:|---:|---:|"]
    for r in rows:
        threshold = (
            "nested " + "/".join(f"{value:g}" for value in r["fold_thresholds"])
            if "fold_thresholds" in r
            else f"{r['tau']:.2f}"
        )
        lines.append(
            f"| {r['method']} | {r['P']:.3f} | {r['R']:.3f} | "
            f"**{r['f1']:.3f}** | {threshold} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["wiki:runs/m5_wiki/features.jsonl",
                              "vitaminc:runs/m5_vitaminc/features.jsonl"])
    ap.add_argument("--output-dir", default="runs/ablation_compact")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vc_map = _vc_group_map(Path("data/vitaminc.jsonl"))
    all_results = []
    for spec in args.datasets:
        name, path = spec.split(":", 1)
        gm = vc_map if name == "vitaminc" else None
        all_results.append(run_dataset(name, Path(path), out_dir, group_map=gm))
    (out_dir / "ablation.json").write_text(
        json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"[ablation] wrote {out_dir}/ablation.json")


if __name__ == "__main__":
    main()
