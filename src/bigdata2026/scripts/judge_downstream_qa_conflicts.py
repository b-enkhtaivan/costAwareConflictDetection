"""LLM-as-judge for downstream RAG-QA answers on CONFLICTS.

Reads ``runs/downstream_qa_conflicts/answers.jsonl`` and labels each
(question, condition, response) one of:

  ACK_CONFLICT  : response explicitly notes the passages disagree or lists
                  multiple positions / answers found in the passages
  ASSERT_SINGLE : response gives a single confident answer without flagging
                  any disagreement
  ABSTAIN       : response says it cannot answer / no info / refuses
  OTHER         : none of the above

Unlike WikiContradict, CONFLICTS does not pair every instance with two clean
gold answers, so the judge looks for the *behavioural* outcome we care about:
does the model surface the contradiction or not?
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bigdata2026.cost_logger import CostLogger
from bigdata2026.api_client import ChatClient, ChatError

JUDGE_SYSTEM = (
    "You are an evaluator. Classify the model response into exactly one "
    "label from the list. Reply with the label only, no explanation."
)

JUDGE_PROMPT = (
    "Question: {q}\n"
    "Correct answer (may be empty): {a}\n\n"
    "Model response:\n{resp}\n\n"
    "Labels:\n"
    "- ACK_CONFLICT  : the response explicitly notes that the source passages "
    "disagree, or it lists multiple competing answers found in the passages.\n"
    "- ASSERT_SINGLE : the response gives one definite answer without "
    "acknowledging any disagreement.\n"
    "- ABSTAIN       : the response says it does not have enough information, "
    "cannot answer, or refuses.\n"
    "- OTHER         : none of the above (off-topic, incoherent, etc.).\n\n"
    "Reply with one label only."
)

VALID = {"ACK_CONFLICT", "ASSERT_SINGLE", "ABSTAIN", "OTHER"}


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
        qid = rec.get("instance_id")
        cond = rec.get("condition")
        if qid is not None and cond is not None:
            done.add((qid, cond))
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", default="runs/downstream_qa_conflicts/answers.jsonl")
    ap.add_argument("--output", default="runs/downstream_qa_conflicts/judged.jsonl")
    ap.add_argument("--model", default="openai4.1")
    ap.add_argument("--max-tokens", type=int, default=10)
    args = ap.parse_args()

    in_path = Path(args.answers)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(out_path)

    rows = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    todo = sum(1 for r in rows if (r["instance_id"], r["condition"]) not in done)
    print(f"[judge-qa-conflicts] {len(rows)} answers, already judged: {len(done)}, to do: {todo}")

    cost_logger = CostLogger(out_path.parent / "cost_judge.jsonl")
    client = ChatClient(model=args.model)
    n_errors = 0
    n_new = 0
    for row in rows:
        key = (row["instance_id"], row["condition"])
        if key in done:
            continue
        resp = (row.get("response") or "").strip()
        if not resp:
            with out_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {**row, "label": "OTHER", "judge_raw": "", "judge_error": row.get("error")},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            n_new += 1
            continue
        prompt = JUDGE_PROMPT.format(
            q=row.get("question", ""),
            a=(row.get("correct_answer") or "").strip(),
            resp=resp,
        )
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": prompt},
        ]
        try:
            res = client.chat(messages=messages, temperature=0.0, max_tokens=args.max_tokens)
            label = _normalize_label(res.content)
            raw = res.content.strip()
            err = None
            cost_logger.log(
                stage="downstream_qa_conflicts_judge",
                model=args.model,
                in_tokens=res.in_tokens,
                out_tokens=res.out_tokens,
                wall_ms=res.wall_ms,
                meta={"condition": row["condition"], "instance_id": row["instance_id"]},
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
    print(f"[judge-qa-conflicts] wrote {n_new} new labels ({n_errors} errors) to {out_path}")


if __name__ == "__main__":
    main()
