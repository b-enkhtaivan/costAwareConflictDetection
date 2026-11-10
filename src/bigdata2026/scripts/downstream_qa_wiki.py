"""Downstream RAG-QA evaluation on WikiContradict (Fig.7).

For each WikiContradict v1 instance, generates an LLM answer under four
conditions over the contradicting passage pair (A, B):

  vanilla : context = [A, B]                  (no detector intervention)
  remove  : context = []                      (M5 flagged conflict -> drop pair)
  tag     : context = [A, B] + conflict tag   (M5 flagged conflict -> keep & tag)
  oracle  : context = [A, B] + gold tag       (gold conflict info)

The "remove" / "tag" conditions are operated on the subset where the
in-domain M5 (best Wiki tau) flags the gold pair; the oracle conditions
use the gold labels directly on all 130 instances.

Output: ``runs/downstream_qa_wiki/answers.jsonl`` (one row per
(instance, condition) tuple).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bigdata2026.cost_logger import CostLogger
from bigdata2026.api_client import ChatClient, ChatError

SYSTEM = (
    "You are a careful assistant answering questions strictly based on the "
    "provided passages. If the passages disagree, explicitly note the "
    "disagreement and report all answers supported by the passages. If no "
    "passage supports an answer, say you do not have enough information."
)

PROMPT_TEMPLATES: dict[str, str] = {
    "vanilla": (
        "Passages:\n"
        "[1] {a}\n"
        "[2] {b}\n\n"
        "Question: {q}\n"
        "Answer:"
    ),
    "remove": (
        "Passages:\n"
        "(no relevant passages were retrieved)\n\n"
        "Question: {q}\n"
        "Answer:"
    ),
    "tag": (
        "Passages (WARNING: the following passages have been flagged as "
        "potentially contradicting each other):\n"
        "[1] {a}\n"
        "[2] {b}\n\n"
        "Question: {q}\n"
        "Answer:"
    ),
    "oracle": (
        "Passages (NOTE: these two passages are known to contradict each "
        "other on this exact topic):\n"
        "[1] {a}\n"
        "[2] {b}\n\n"
        "Question: {q}\n"
        "Answer:"
    ),
}


def _load_qa(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_m5_scores(features_path: Path) -> dict[str, float]:
    """Map ``question_id -> max p_oof`` over candidate pairs that include
    both ``wc:i:A`` and ``wc:i:B`` (the gold contradicting pair)."""
    by_q: dict[str, float] = {}
    with features_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            a, b = row["a"], row["b"]
            pa = a.split(":")
            pb = b.split(":")
            if (
                len(pa) >= 3
                and len(pb) >= 3
                and pa[0] == "wc"
                and pa[1] == pb[1]
                and {pa[2], pb[2]} == {"A", "B"}
            ):
                qid = f"wc:{pa[1]}"
                prev = by_q.get(qid, 0.0)
                if float(row.get("p_oof", 0.0)) > prev:
                    by_q[qid] = float(row.get("p_oof", 0.0))
    return by_q


def _load_checkpoint(path: Path) -> set[tuple[str, str]]:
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
        "--qa",
        default=(
            "data/raw/wikipediaContradict_Benchmark-main/WikiContradict/"
            "dataset/WikiContradict_dataset_v1.json"
        ),
    )
    ap.add_argument(
        "--m5-features",
        default="runs/m5_wiki/features.jsonl",
        help="Used only to mark whether M5 flags each gold pair (tau).",
    )
    ap.add_argument(
        "--m5-tau",
        type=float,
        default=0.15,
        help="Threshold for marking a pair as M5-flagged in this run.",
    )
    ap.add_argument("--output-dir", default="runs/downstream_qa_wiki")
    ap.add_argument("--model", default="openai4.1-mini")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument(
        "--conditions",
        default="vanilla,remove,tag,oracle",
        help="Comma-separated subset of conditions to run.",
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
    client = ChatClient(model=args.model)
    done = _load_checkpoint(answers_path)
    print(
        f"[downstream-qa] {len(qa)} instances, {len(conditions)} conditions, "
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
                stage="downstream_qa",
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
        f"[downstream-qa] wrote {n_new} new answers "
        f"({n_errors} API errors) to {answers_path}"
    )


if __name__ == "__main__":
    main()
