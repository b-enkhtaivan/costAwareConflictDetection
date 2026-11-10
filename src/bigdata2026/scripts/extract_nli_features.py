"""Extract bidirectional NLI features (max / mean / topp) per candidate pair.

The v0 ``train_m5.py`` only uses ``nli_fwd_max`` from the cached bi-max scores
in ``runs/sweep_m3_mdeberta/nli_scores.jsonl``. This script computes the full
6-tuple ``{fwd, rev} x {max, mean, topp}`` over the same Top-k candidate pairs
and writes them to ``runs/m5_nli_features/nli_features.jsonl``.

It scores sentence-pair NLI in both directions explicitly, so the per-pair cost
is ~2x the original bi-mDeBERTa pass (the sweep already paid ~8.7h on CPU).

Usage::

    python -m bigdata2026.scripts.extract_nli_features \\
        --config configs/proposed_m3_mdeberta.yaml \\
        --output runs/m5_nli_features/nli_features.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from bigdata2026.runner import _embed, _load_dataset
from bigdata2026.schemas import RunConfig
from bigdata2026.stages import candidate_gen

_SENT = re.compile(r"(?<=[。．\.!?！？])\s*")


def _split(text: str) -> list[str]:
    s = [x.strip() for x in _SENT.split(text) if x.strip()]
    return s or [text.strip()]


def _aggregate(probs: np.ndarray, topp: float) -> dict[str, float]:
    if probs.size == 0:
        return {"max": 0.0, "mean": 0.0, "topp": 0.0}
    n = max(1, int(np.ceil(topp * probs.size)))
    return {
        "max": float(probs.max()),
        "mean": float(probs.mean()),
        "topp": float(np.sort(probs)[-n:].mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/proposed_m3_mdeberta.yaml")
    ap.add_argument("--output", default="runs/m5_nli_features/nli_features.jsonl")
    ap.add_argument(
        "--model",
        default="MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
    )
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--topp", type=float, default=0.2)
    ap.add_argument(
        "--max-sents",
        type=int,
        default=0,
        help="If >0, cap each document to the first N sentences before scoring (saves time on long docs like ContraDoc).",
    )
    args = ap.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = RunConfig(**yaml.safe_load(f))

    dataset = _load_dataset(cfg.dataset)
    records_by_id = {r.id: r for r in dataset.records}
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
    print(f"[nli-feat] {len(pairs)} candidate pairs")

    # Resume: skip pairs already in the output file.
    done: set[tuple[str, str]] = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            done.add((r["a"], r["b"]))
        print(f"[nli-feat] resume: {len(done)} pairs already done")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    mdl = AutoModelForSequenceClassification.from_pretrained(args.model).to(device).eval()
    id2label = getattr(mdl.config, "id2label", {}) or {}
    contra_idx = next(
        (int(i) for i, n in id2label.items() if "contradict" in str(n).lower()), 2
    )
    print(f"[nli-feat] device={device} contradiction_idx={contra_idx}")

    @torch.inference_mode()
    def score(sent_pairs: list[tuple[str, str]]) -> np.ndarray:
        probs = np.zeros(len(sent_pairs), dtype=np.float32)
        for s in range(0, len(sent_pairs), args.batch_size):
            batch = sent_pairs[s : s + args.batch_size]
            enc = tok(
                [a for a, _ in batch],
                [b for _, b in batch],
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            ).to(device)
            logits = mdl(**enc).logits
            probs[s : s + len(batch)] = (
                torch.softmax(logits, dim=-1)[:, contra_idx].cpu().numpy()
            )
        return probs

    t0 = time.time()
    with out.open("a", encoding="utf-8") as f:
        for i, (a, b) in enumerate(pairs):
            if (a, b) in done:
                continue
            sa = _split(records_by_id[a].text)
            sb = _split(records_by_id[b].text)
            if args.max_sents > 0:
                sa = sa[: args.max_sents]
                sb = sb[: args.max_sents]
            fwd = [(x, y) for x in sa for y in sb]
            rev = [(y, x) for x in sa for y in sb]
            fwd_probs = score(fwd)
            rev_probs = score(rev)
            row = {
                "a": a,
                "b": b,
                "fwd": _aggregate(fwd_probs, args.topp),
                "rev": _aggregate(rev_probs, args.topp),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if (i + 1) % 20 == 0:
                elapsed = time.time() - t0
                rate = (i + 1 - len(done)) / max(1.0, elapsed)
                eta = (len(pairs) - (i + 1)) / max(1e-6, rate)
                print(
                    f"[nli-feat] {i + 1}/{len(pairs)} elapsed={elapsed:.0f}s "
                    f"rate={rate:.2f}p/s eta={eta / 60:.1f}min",
                    flush=True,
                )

    print(f"[nli-feat] done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
