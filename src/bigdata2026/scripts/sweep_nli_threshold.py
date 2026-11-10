"""NLI threshold sweep that reuses cached NLI scores and LLM judge decisions.

Why this exists
---------------
``proposed_m1`` (threshold 0.7) collapsed recall from 0.763 to 0.518 versus the
sim-only baseline. We want the cost / F1 Pareto across multiple NLI thresholds
without re-running the expensive NLI stage 5 times or re-asking the LLM about
pairs we have already judged.

Pipeline
--------
1. Compute embeddings + Top-k candidate pairs (cheap; deterministic).
2. Run the NLI stage once and persist contradiction scores per pair to
   ``runs/sweep_m1/nli_scores.jsonl`` (skipped if the file already exists).
3. Pre-seed a *shared* LLM judge checkpoint
   ``runs/sweep_m1/judge_shared.jsonl`` from the existing
   ``runs/proposed_m1/judge_0_openai4.1-mini.jsonl`` so the θ=0.7 sweep point
   is free and lower-θ points only spend LLM calls on *new* pairs.
4. For each θ in --thresholds (default 0.3, 0.4, 0.5, 0.6, 0.7), select pairs
   whose NLI score ≥ θ, run the judge with the shared ckpt, and write
   ``runs/sweep_m1/theta_{θ}/summary.json`` plus a combined
   ``runs/sweep_m1/sweep_summary.json``.

Re-running is safe — caches at every stage are reused.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from bigdata2026.cost_logger import CostLogger
from bigdata2026.metrics import bootstrap_f1_ci, detection_scores
from bigdata2026.runner import _embed, _load_dataset
from bigdata2026.schemas import ContradictionPair, RunConfig
from bigdata2026.stages import candidate_gen
from bigdata2026.stages.llm_judge import LLMConfig, LLMJudge
from bigdata2026.stages.nli_filter import NLIConfig, NLIFilter


def _candidate_pairs(cfg: RunConfig, dataset) -> list[tuple[str, str]]:
    emb_model = cfg.candidate_gen.get(
        "embedding_model", "intfloat/multilingual-e5-large"
    )
    emb_backend = cfg.candidate_gen.get("embedding_backend", "local")
    embeddings = _embed(dataset.records, emb_model, backend=emb_backend)
    return candidate_gen.generate(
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


def _compute_or_load_nli_scores(
    cfg: RunConfig,
    dataset,
    pairs: list[tuple[str, str]],
    cache_path: Path,
    cost_logger: CostLogger,
) -> dict[tuple[str, str], float]:
    if cache_path.exists():
        scores: dict[tuple[str, str], float] = {}
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            scores[(rec["a"], rec["b"])] = float(rec["score"])
        # only return cached scores for the pairs we actually need
        return {p: scores[p] for p in pairs if p in scores}

    nli = NLIFilter(NLIConfig(**cfg.nli_filter), cost_logger=cost_logger)
    records_by_id = {r.id: r for r in dataset.records}
    scored = nli.score_pairs(records_by_id, pairs)
    with cache_path.open("w", encoding="utf-8") as f:
        for (a, b), s in scored.items():
            f.write(json.dumps({"a": a, "b": b, "score": float(s)}) + "\n")
    return scored


def _seed_shared_ckpt(shared_ckpt: Path, sources: list[Path]) -> None:
    if shared_ckpt.exists():
        return
    seen: set[tuple[str, str]] = set()
    shared_ckpt.parent.mkdir(parents=True, exist_ok=True)
    with shared_ckpt.open("w", encoding="utf-8") as out:
        for src in sources:
            if not src.exists():
                continue
            for line in src.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = (rec.get("a"), rec.get("b"))
                if key in seen or key[0] is None:
                    continue
                seen.add(key)
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _eval_at_threshold(
    theta: float,
    nli_scores: dict[tuple[str, str], float],
    dataset,
    cfg: RunConfig,
    out_dir: Path,
    shared_ckpt: Path,
    cost_logger: CostLogger,
) -> dict[str, Any]:
    selected = [p for p, s in nli_scores.items() if s >= theta]
    records_by_id = {r.id: r for r in dataset.records}
    judge_cfg = {k: v for k, v in cfg.llm_judge.items() if k != "cascade"}
    judge = LLMJudge(LLMConfig(**judge_cfg), cost_logger=cost_logger)
    positives = judge.judge_pairs(
        records_by_id, selected, checkpoint_path=shared_ckpt
    )
    predicted = [
        ContradictionPair(id_a=a, id_b=b, source="sweep") for a, b in positives
    ]
    scores = detection_scores(predicted, dataset.gold_pairs)
    f1_lo, f1_hi = bootstrap_f1_ci(predicted, dataset.gold_pairs, seed=cfg.seed)
    theta_dir = out_dir / f"theta_{theta:.2f}"
    theta_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "threshold": theta,
        "n_candidates_after_nli": len(selected),
        "n_predicted": len(predicted),
        "n_gold": len(dataset.gold_pairs),
        "precision": scores.precision,
        "recall": scores.recall,
        "f1": scores.f1,
        "f1_ci95": [f1_lo, f1_hi],
    }
    (theta_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (theta_dir / "predictions.jsonl").write_text(
        "\n".join(
            json.dumps({"a": a, "b": b}, ensure_ascii=False) for a, b in positives
        ),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        default="configs/proposed_m1.yaml",
        help="Base run config (used for dataset / candidate_gen / nli_filter / llm_judge).",
    )
    ap.add_argument(
        "--output-dir",
        default="runs/sweep_m1",
        help="Output directory for sweep artifacts.",
    )
    ap.add_argument(
        "--thresholds",
        default="0.3,0.4,0.5,0.6,0.7",
        help="Comma-separated NLI thresholds to sweep.",
    )
    ap.add_argument(
        "--seed-ckpt",
        default="runs/proposed_m1/judge_0_openai4.1-mini.jsonl",
        help="Existing judge checkpoint to seed the shared cache from.",
    )
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = RunConfig(**raw)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cost_logger = CostLogger(out_dir / "cost.jsonl")

    dataset = _load_dataset(cfg.dataset)
    pairs = _candidate_pairs(cfg, dataset)
    print(
        f"[sweep] {len(dataset.records)} records, {len(pairs)} candidate pairs"
    )

    nli_cache = out_dir / "nli_scores.jsonl"
    print(f"[sweep] NLI scoring (cache: {nli_cache})")
    nli_scores = _compute_or_load_nli_scores(
        cfg, dataset, pairs, nli_cache, cost_logger
    )
    print(f"[sweep] NLI scores ready: {len(nli_scores)} pairs")

    shared_ckpt = out_dir / "judge_shared.jsonl"
    _seed_shared_ckpt(shared_ckpt, [Path(args.seed_ckpt)])
    print(f"[sweep] judge ckpt: {shared_ckpt} (seeded={shared_ckpt.exists()})")

    thresholds = [float(t.strip()) for t in args.thresholds.split(",")]
    sweep: list[dict[str, Any]] = []
    for theta in thresholds:
        print(f"[sweep] theta={theta}")
        summary = _eval_at_threshold(
            theta, nli_scores, dataset, cfg, out_dir, shared_ckpt, cost_logger
        )
        print(
            f"  -> P={summary['precision']:.3f} R={summary['recall']:.3f} "
            f"F1={summary['f1']:.3f} (n_pred={summary['n_predicted']}, "
            f"n_judge={summary['n_candidates_after_nli']})"
        )
        sweep.append(summary)

    sweep_summary = {
        "config": args.config,
        "thresholds": thresholds,
        "results": sweep,
        "cost_total": cost_logger.summary(),
    }
    (out_dir / "sweep_summary.json").write_text(
        json.dumps(sweep_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[sweep] wrote {out_dir / 'sweep_summary.json'}")


if __name__ == "__main__":
    main()
