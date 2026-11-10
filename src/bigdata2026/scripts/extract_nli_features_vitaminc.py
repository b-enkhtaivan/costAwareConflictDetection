"""Extract bidirectional NLI features for VitaminC paired (claim, evidence).

VitaminC is naturally paired: each JSONL row provides one (claim, evidence)
pair with a SUPPORTS / REFUTES / NEI label. We bypass the all-pairs Top-k
explosion (would be 55k x 55k) and score only the row-level pairs, giving
the same {fwd, rev} x {max, mean, topp} 6-tuple as ``extract_nli_features``.

Output JSONL rows (one per pair):
    {"a": "c:<id>", "b": "e:<id>", "fwd": {...}, "rev": {...}}
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

_SENT = re.compile(r"(?<=[\.!?])\s+")


def _split(text: str) -> list[str]:
    s = [x.strip() for x in _SENT.split(text or "") if x.strip()]
    return s or [(text or "").strip() or " "]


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
    ap.add_argument("--input", default="data/vitaminc.jsonl")
    ap.add_argument(
        "--output", default="runs/m5_nli_features_vitaminc/nli_features.jsonl"
    )
    ap.add_argument(
        "--model",
        default="MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
    )
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--topp", type=float, default=0.2)
    ap.add_argument("--max-sents", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="If >0, cap rows for smoke test.")
    args = ap.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows: list[tuple[str, str, str, str]] = []  # (cid, eid, claim, evidence)
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            uid = str(o["id"])
            rows.append((f"c:{uid}", f"e:{uid}", o["claim"], o["evidence"]))
            if args.limit and len(rows) >= args.limit:
                break
    print(f"[vc-nli] {len(rows)} pairs")

    done: set[tuple[str, str]] = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["a"], r["b"]))
        print(f"[vc-nli] resume: {len(done)} done")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    mdl = (
        AutoModelForSequenceClassification.from_pretrained(args.model)
        .to(device)
        .eval()
    )
    id2label = getattr(mdl.config, "id2label", {}) or {}
    contra_idx = next(
        (int(i) for i, n in id2label.items() if "contradict" in str(n).lower()), 2
    )
    print(f"[vc-nli] device={device} contra_idx={contra_idx}")

    @torch.inference_mode()
    def score(pairs: list[tuple[str, str]]) -> np.ndarray:
        probs = np.zeros(len(pairs), dtype=np.float32)
        for s in range(0, len(pairs), args.batch_size):
            batch = pairs[s : s + args.batch_size]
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
        for i, (cid, eid, claim, evidence) in enumerate(rows):
            if (cid, eid) in done:
                continue
            sa = _split(claim)[: args.max_sents]
            sb = _split(evidence)[: args.max_sents]
            fwd = [(x, y) for x in sa for y in sb]
            rev = [(y, x) for x in sa for y in sb]
            fwd_probs = score(fwd)
            rev_probs = score(rev)
            f.write(
                json.dumps(
                    {
                        "a": cid,
                        "b": eid,
                        "fwd": _aggregate(fwd_probs, args.topp),
                        "rev": _aggregate(rev_probs, args.topp),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if (i + 1) % 200 == 0:
                el = time.time() - t0
                processed = i + 1 - len(done)
                rate = processed / max(1.0, el)
                eta = (len(rows) - (i + 1)) / max(1e-6, rate)
                print(
                    f"[vc-nli] {i + 1}/{len(rows)} elapsed={el:.0f}s "
                    f"rate={rate:.2f}p/s eta={eta / 60:.1f}min",
                    flush=True,
                )

    print(f"[vc-nli] done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
