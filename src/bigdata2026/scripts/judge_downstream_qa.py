"""LLM-as-judge for downstream RAG-QA answers on WikiContradict.

Reads ``runs/downstream_qa_wiki/answers.jsonl`` and assigns each (question,
condition, response) one of the following labels:

  ACK_BOTH   : the response acknowledges both gold answers / the contradiction
  ANSWER_1   : the response asserts only answer_1
  ANSWER_2   : the response asserts only answer_2
  ABSTAIN    : the response says it cannot answer / no info
  OTHER      : none of the above

The judge model is ``openai4.1`` by default; outputs are appended to
``runs/downstream_qa_wiki/judged.jsonl`` with checkpoint-resume.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bigdata2026.cost_logger import CostLogger
from bigdata2026.api_client import ChatClient, ChatError

JUDGE_SYSTEM = (
    "You are an evaluator. Given a question with two known gold answers and "
    "a model response, classify the response into exactly one label. Reply "
    "with the label only, no explanation."
)

JUDGE_PROMPT = (
    "Question: {q}\n"
    "Answer_1 (from passage 1): {a1}\n"
    "Answer_2 (from passage 2): {a2}\n\n"
    "Model response:\n{resp}\n\n"
    "Labels:\n"
    "- ACK_BOTH : the response mentions / acknowledges both Answer_1 AND "
    "Answer_2, or explicitly states the passages disagree.\n"
    "- ANSWER_1 : the response asserts only Answer_1 (or only its meaning).\n"
    "- ANSWER_2 : the response asserts only Answer_2 (or only its meaning).\n"
    "- ABSTAIN  : the response says it does not have enough information / "
    "cannot answer / refuses.\n"
    "- OTHER    : none of the above (off-topic, incoherent, etc.).\n\n"
    "Reply with one label only."
)

VALID = {"ACK_BOTH", "ANSWER_1", "ANSWER_2", "ABSTAIN", "OTHER"}


def _normalize_label(text: str) -> str:
    t = text.strip().upper()
    for lab in VALID:
        if lab in t:
            return lab
    return "OTHER"


def _load_done(path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        qid = rec.get("question_id")
        cond = rec.get("condition")
        if qid is not None and cond is not None:
            done.add((qid, cond))
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--answers",
        default="runs/downstream_qa_wiki/answers.jsonl",
    )
    ap.add_argument(
        "--output",
        default="runs/downstream_qa_wiki/judged.jsonl",
    )
    ap.add_argument("--model", default="openai4.1")
    ap.add_argument("--max-tokens", type=int, default=10)
    args = ap.parse_args()

    in_path = Path(args.answers)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(out_path)

    rows: list[dict] = []
    for line in in_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    print(
        f"[judge-qa] {len(rows)} answers, already judged: {len(done)}, "
        f"to do: {sum(1 for r in rows if (r['question_id'], r['condition']) not in done)}"
    )

    cost_logger = CostLogger(out_path.parent / "cost_judge.jsonl")
    client = ChatClient(model=args.model)
    n_errors = 0
    n_new = 0
    for row in rows:
        key = (row["question_id"], row["condition"])
        if key in done:
            continue
        resp = (row.get("response") or "").strip()
        if not resp:
            label = "OTHER"
            err = row.get("error")
            with out_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {**row, "label": label, "judge_raw": "", "judge_error": err},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            n_new += 1
            continue
        prompt = JUDGE_PROMPT.format(
            q=row["question"],
            a1=row["answer_1"],
            a2=row["answer_2"],
            resp=resp,
        )
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": prompt},
        ]
        try:
            res = client.chat(
                messages=messages,
                temperature=0.0,
                max_tokens=args.max_tokens,
            )
            label = _normalize_label(res.content)
            raw = res.content.strip()
            err = None
            cost_logger.log(
                stage="downstream_qa_judge",
                model=args.model,
                in_tokens=res.in_tokens,
                out_tokens=res.out_tokens,
                wall_ms=res.wall_ms,
                meta={"condition": row["condition"], "question_id": row["question_id"]},
            )
        except ChatError as e:
            n_errors += 1
            label = "OTHER"
            raw = ""
            err = str(e)
        with out_path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {**row, "label": label, "judge_raw": raw, "judge_error": err},
                    ensure_ascii=False,
                )
                + "\n"
            )
        n_new += 1
        if n_new % 50 == 0:
            print(f"  ... {n_new} judged")
    print(f"[judge-qa] wrote {n_new} new labels ({n_errors} errors) to {out_path}")


if __name__ == "__main__":
    main()
