"""Build the JQaRA-500 pseudo-DB used in the 国内大会 paper.

Steps:
  1. Read a user-obtained ``hotchpotch/JQaRA`` JSONL export.
  2. Sample N_ORIG unique passages by ``passage_row_id`` (default 250).
  3. For each sampled passage, call openai5-mini via API to produce a
     perturbed variant that flips a single factual point.
  4. Write originals + perturbed records to ``data/jqara_500.jsonl`` in the
     schema expected by ``bigdata2026.datasets.jqara.load_jqara``:
        {"id":..., "text":..., "orig_id"?:..., "meta": {...}}

Run from repo root:
    python -m bigdata2026.scripts.build_jqara_500 \
        --source data/raw/jqara.jsonl --allow-api \
        --out data/jqara_500.jsonl --n-orig 250 --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

from ..api_client import ChatClient
from .fetch_datasets import sample_jqara

PERTURB_PROMPT = (
    "次の文章の主要な事実(年号・人名・場所・数値・関係性のいずれか一つ)を"
    "1点だけ反転または改変し、他の情報はできるだけ保ったまま、"
    "自然な日本語で同じ程度の長さの改変版を出力してください。"
    "前置きや説明は不要で、改変後の本文のみを出力してください。\n\n"
    "原文:\n{text}\n"
)


def _perturb(client: ChatClient, text: str, max_tokens: int) -> str:
    result = client.chat(
        messages=[{"role": "user", "content": PERTURB_PROMPT.format(text=text)}],
        max_tokens=max_tokens,
    )
    return result.content.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, type=Path, help="Locally obtained JQaRA JSONL export")
    ap.add_argument("--allow-api", action="store_true", help="Consent to paid inference and sending source passages to the API")
    ap.add_argument("--out", default="data/jqara_500.jsonl")
    ap.add_argument("--n-orig", type=int, default=250)
    ap.add_argument("--split", default="test", choices=["test", "dev", "unused"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="openai5-mini")
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="reasoning models reserve tokens for hidden thoughts; keep generous",
    )
    ap.add_argument(
        "--dry-run",
        type=int,
        default=0,
        help="if >0, perturb only the first N samples (smoke test)",
    )
    args = ap.parse_args()
    if not args.allow_api:
        ap.error("Generation sends passages to the configured API and may incur charges; pass --allow-api to proceed")
    if not args.source.is_file():
        ap.error("Missing local source. Obtain JQaRA before running this generator")

    out_path = Path(args.out)
    if out_path.exists():
        ap.error("Output exists; use a new --out path")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] sampling {args.n_orig} unique JQaRA passages from {args.split} split…")
    originals = sample_jqara(args.source, args.n_orig, args.seed)
    print(f"      got {len(originals)} originals")

    client = ChatClient(model=args.model)
    n_target = args.dry_run if args.dry_run > 0 else len(originals)
    print(f"[2/3] perturbing {n_target} passages via {args.model} (API)…")

    with out_path.open("w", encoding="utf-8") as f:
        # write originals first
        for src in originals:
            rec = {
                "id": f"o:{src['passage_row_id']}",
                "text": src["text"],
                "meta": {
                    "source": "jqara",
                    "split": args.split,
                    "title": src.get("title"),
                    "passage_row_id": src["passage_row_id"],
                    "kind": "original",
                },
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        # write perturbed
        n_ok = 0
        n_fail = 0
        t0 = time.time()
        for i, src in enumerate(originals[:n_target]):
            try:
                new_text = _perturb(client, src["text"], args.max_tokens)
            except Exception as e:  # pragma: no cover — network failures
                n_fail += 1
                print(f"  [skip {i}] {type(e).__name__}: {e}")
                continue
            if not new_text:
                n_fail += 1
                print(f"  [skip {i}] empty completion")
                continue
            rec = {
                "id": f"p:{src['passage_row_id']}",
                "text": new_text,
                "orig_id": f"o:{src['passage_row_id']}",
                "meta": {
                    "source": "jqara",
                    "split": args.split,
                    "title": src.get("title"),
                    "passage_row_id": src["passage_row_id"],
                    "kind": "perturbed",
                    "generator": args.model,
                },
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_ok += 1
            if (i + 1) % 25 == 0 or i + 1 == n_target:
                dt = time.time() - t0
                print(f"  [{i + 1}/{n_target}] ok={n_ok} fail={n_fail} {dt:.1f}s")

    print(f"[3/3] wrote {out_path}  originals={len(originals)} perturbed_ok={n_ok} fail={n_fail}")


if __name__ == "__main__":
    main()
