"""YAML-driven pipeline runner.

Pipeline order (any stage may be disabled in the config):
  embeddings -> candidate_gen -> optional nli_filter -> llm_judge(s) -> output

This runner implements the baselines/cascades. Learned-filter training and
cross-validation are separate scripts; see REPRODUCING.md.

Cascading LLM judges: list of LLMConfig dicts under `llm_judge.cascade`.
Each subsequent judge only sees pairs the previous judge accepted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .cost_logger import CostLogger
from .api_client import EmbeddingsClient
from .datasets.contradoc import load_contradoc
from .datasets.conflicts import load_conflicts
from .datasets.econ import load_econ
from .datasets.fever_contra import load_fever_contra
from .datasets.jqara import load_jqara
from .datasets.vitaminc import load_vitaminc
from .datasets.wiki_contradict import load_wiki_contradict
from .metrics import bootstrap_f1_ci, detection_scores
from .schemas import ContradictionPair, Dataset, RunConfig
from .stages import candidate_gen
from .stages.llm_judge import LLMConfig, LLMJudge
from .stages.nli_filter import NLIConfig, NLIFilter


def _load_dataset(cfg: dict[str, Any]) -> Dataset:
    name = cfg["name"].lower()
    if name == "jqara":
        return load_jqara(cfg["path"])
    if name == "contradoc":
        return load_contradoc(cfg["path"])
    if name in {"wiki_contradict", "wikicontradict"}:
        return load_wiki_contradict(cfg["path"])
    if name in {"fever_contra", "fever"}:
        return load_fever_contra(cfg["path"])
    if name == "econ":
        return load_econ(cfg["path"])
    if name == "conflicts":
        return load_conflicts(cfg["path"])
    if name in {"vitaminc", "vitamin_c"}:
        return load_vitaminc(cfg["path"])
    raise ValueError(f"Unknown dataset: {name}")


def _embed(records, model_name: str, backend: str = "local") -> np.ndarray:
    """Embed records.

    backend="local" -> sentence-transformers (e.g. intfloat/multilingual-e5-large)
    backend="api"   -> OpenAI-compatible API (e.g. text-embedding-3-large)
    """
    if backend == "api":
        client = EmbeddingsClient(model=model_name)
        vecs = client.embed([r.text for r in records])
        return np.asarray(vecs, dtype=np.float32)
    if backend != "local":
        raise ValueError(f"Unknown embedding backend: {backend}")
    from sentence_transformers import SentenceTransformer  # lazy import

    model = SentenceTransformer(model_name)
    texts = [f"passage: {r.text}" for r in records]
    return np.asarray(
        model.encode(texts, batch_size=32, show_progress_bar=False), dtype=np.float32
    )


def run(config_path: str | Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = RunConfig(**raw)
    if cfg.learned_filter is not None:
        raise ValueError(
            "The baseline runner does not execute a learned_filter stage. "
            "Use the cached-feature training/evaluation scripts in REPRODUCING.md."
        )

    output_dir = Path(cfg.output_dir) / cfg.name
    output_dir.mkdir(parents=True, exist_ok=True)
    cost_logger = CostLogger(output_dir / "cost.jsonl")

    dataset = _load_dataset(cfg.dataset)
    records_by_id = {r.id: r for r in dataset.records}

    emb_model = cfg.candidate_gen.get("embedding_model", "intfloat/multilingual-e5-large")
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

    if cfg.nli_filter is not None:
        nli = NLIFilter(NLIConfig(**cfg.nli_filter), cost_logger=cost_logger)
        kept = nli.filter_pairs(records_by_id, pairs)
        pairs = [p for p, _ in kept]

    cascade = cfg.llm_judge.get("cascade") or [
        {k: v for k, v in cfg.llm_judge.items() if k != "cascade"}
    ]
    for i, stage_cfg in enumerate(cascade):
        judge = LLMJudge(LLMConfig(**stage_cfg), cost_logger=cost_logger)
        ckpt = output_dir / (
            f"judge_{i}_{stage_cfg.get('model', 'model')}.jsonl"
        )
        pairs = judge.judge_pairs(records_by_id, pairs, checkpoint_path=ckpt)

    predicted = [ContradictionPair(id_a=a, id_b=b, source="pipeline") for a, b in pairs]
    scores = detection_scores(predicted, dataset.gold_pairs)
    f1_lo, f1_hi = bootstrap_f1_ci(predicted, dataset.gold_pairs, seed=cfg.seed)
    summary = {
        "name": cfg.name,
        "n_records": len(dataset.records),
        "n_predicted": len(predicted),
        "n_gold": len(dataset.gold_pairs),
        "precision": scores.precision,
        "recall": scores.recall,
        "f1": scores.f1,
        "f1_ci95": [f1_lo, f1_hi],
        "cost": cost_logger.summary(),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "predictions.jsonl").write_text(
        "\n".join(json.dumps({"a": a, "b": b}, ensure_ascii=False) for a, b in pairs),
        encoding="utf-8",
    )

    if cfg.dataset.get("wandb") or raw.get("wandb"):
        try:
            import wandb  # noqa: WPS433

            wcfg = raw.get("wandb") or {}
            wandb.init(
                project=wcfg.get("project", "bigdata2026"),
                name=cfg.name,
                config=raw,
                reinit=True,
            )
            usd_total = sum(v["usd"] for v in summary["cost"].values())
            tok_total = sum(v["in_tokens"] + v["out_tokens"] for v in summary["cost"].values())
            wandb.log(
                {
                    "f1": summary["f1"],
                    "precision": summary["precision"],
                    "recall": summary["recall"],
                    "usd_total": usd_total,
                    "tokens_total": tok_total,
                    "n_predicted": summary["n_predicted"],
                }
            )
            wandb.finish()
        except Exception as e:  # pragma: no cover — wandb is optional
            print(f"[warn] wandb logging skipped: {e}")

    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    summary = run(args.config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
