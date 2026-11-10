"""Downstream RAG-QA on WikiContradict using a vLLM-served open model.

This is a thin wrapper around :mod:`bigdata2026.scripts.downstream_qa_wiki`
that injects :class:`bigdata2026.vllm_client.VLLMChatClient` in place of
:class:`bigdata2026.api_client.ChatClient`.  Outputs go to a separate
directory (default ``runs/downstream_qa_wiki_qwen32b``) so the original
openai4.1-mini run is preserved untouched.

Usage:
    # 1) start the vLLM server (see scripts/serve_qwen32b.sh)
    # 2) run the answerer:
    python -m bigdata2026.scripts.downstream_qa_wiki_qwen \\
        --model Qwen/Qwen2.5-32B-Instruct \\
        --base-url http://localhost:8000/v1 \\
        --output-dir runs/downstream_qa_wiki_qwen32b
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bigdata2026.cost_logger import CostLogger
from bigdata2026.api_client import ChatError
from bigdata2026.scripts.downstream_qa_wiki import (
    PROMPT_TEMPLATES,
    SYSTEM,
    _load_checkpoint,
    _load_m5_scores,
    _load_qa,
)
from bigdata2026.vllm_client import VLLMChatClient


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--qa",
        default=(
            "data/raw/wikipediaContradict_Benchmark-main/WikiContradict/"
            "dataset/WikiContradict_dataset_v1.json"
        ),
    )
    ap.add_argument("--m5-features", default="runs/m5_wiki/features.jsonl")
    ap.add_argument("--m5-tau", type=float, default=0.15)
    ap.add_argument("--output-dir", default="runs/downstream_qa_wiki_qwen32b")
    ap.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument(
        "--conditions",
        default="vanilla,remove,tag,oracle",
    )
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    qa = _load_qa(Path(args.qa))
    m5_scores = _load_m5_scores(Path(args.m5_features))
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for c in conditions:
        if c not in PROMPT_TEMPLATES:
            raise SystemExit(f"unknown condition: {c}")

    answers_path = out_dir / "answers.jsonl"
    cost_logger = CostLogger(out_dir / "cost.jsonl")
    client = VLLMChatClient(
        model=args.model, base_url=args.base_url, api_key=args.api_key
    )
    done = _load_checkpoint(answers_path)
    print(
        f"[downstream-qa-qwen] {len(qa)} instances, {len(conditions)} conditions, "
        f"already done: {len(done)}"
    )

    n_errors = 0
    n_new = 0
    for i, item in enumerate(qa):
        ar = item["annotationResult"]
        q = ar.get("question1")
        a_text = ar.get("paragraphA_information_standalone")
        b_text = ar.get("paragraphB_information_standalone")
        if not (q and a_text and b_text):
            continue
        qid = f"wc:{i}"
        m5_score = m5_scores.get(qid, 0.0)
        m5_flagged = m5_score >= args.m5_tau
        for cond in conditions:
            if (qid, cond) in done:
                continue
            prompt = PROMPT_TEMPLATES[cond].format(a=a_text, b=b_text, q=q)
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ]
            try:
                res = client.chat(
                    messages=messages,
                    temperature=0.0,
                    max_tokens=args.max_tokens,
                )
                content = res.content.strip()
                err = None
                in_tokens = res.in_tokens
                out_tokens = res.out_tokens
                wall_ms = res.wall_ms
            except ChatError as e:
                n_errors += 1
                content = ""
                err = str(e)
                in_tokens = 0
                out_tokens = 0
                wall_ms = 0.0
            cost_logger.log(
                stage="downstream_qa_qwen",
                model=args.model,
                in_tokens=in_tokens,
                out_tokens=out_tokens,
                wall_ms=wall_ms,
                meta={"condition": cond, "question_id": qid},
            )
            row = {
                "question_id": qid,
                "condition": cond,
                "question": q,
                "answer_1": ar.get("question1_answer1"),
                "answer_2": ar.get("question1_answer2"),
                "paragraph_a": a_text,
                "paragraph_b": b_text,
                "m5_score": m5_score,
                "m5_flagged": m5_flagged,
                "response": content,
                "error": err,
            }
            with answers_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_new += 1
            if n_new % 20 == 0:
                print(f"  ... {n_new} new answers written")
    print(
        f"[downstream-qa-qwen] wrote {n_new} new answers "
        f"({n_errors} errors) to {answers_path}"
    )


if __name__ == "__main__":
    main()
