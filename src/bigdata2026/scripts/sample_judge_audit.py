"""Stratified-by-label sampler for human spot-check of downstream-QA judge labels.

Reads one or more `judged.jsonl` files (Fig.7 Wiki, Fig.7 Wiki-Qwen, Fig.7
CONFLICTS) and produces a single TSV with a fixed seed, balanced across
``label`` classes, ready for a human reviewer to fill in the ``human_label``
column. After reviewers fill in ``human_label`` for each row, run
``score_judge_audit.py`` on the completed TSV to get Cohen's kappa and the
per-class confusion matrix.

TSV columns:
    audit_id        running 1..N
    source          one of {wiki, wiki_qwen, conflicts}
    instance_or_qid wc:* or cf:* identifier
    condition       vanilla|remove|tag|oracle
    judge_label     model-predicted label
    human_label     left blank for the reviewer
    question        original question
    response_excerpt first ~800 chars of the answerer response
    notes           blank
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path


SOURCES = {
    "wiki": "runs/downstream_qa_wiki/judged.jsonl",
    "wiki_qwen": "runs/downstream_qa_wiki_qwen32b/judged.jsonl",
    "conflicts": "runs/downstream_qa_conflicts/judged.jsonl",
}


def _load(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def _stratified_sample(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Sample n rows roughly balanced across label classes, dropping rows
    whose judge_error is non-null."""
    valid = [r for r in rows if not r.get("judge_error") and r.get("label")]
    by_label: dict[str, list[dict]] = defaultdict(list)
    for r in valid:
        by_label[r["label"]].append(r)
    classes = sorted(by_label.keys())
    per_class = max(1, n // max(1, len(classes)))
    picked = []
    for cls in classes:
        bucket = by_label[cls]
        rng.shuffle(bucket)
        picked.extend(bucket[:per_class])
    # Top up with random extras to reach exactly n.
    leftover = [r for r in valid if r not in picked]
    rng.shuffle(leftover)
    picked.extend(leftover[: max(0, n - len(picked))])
    rng.shuffle(picked)
    return picked[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sources",
        nargs="*",
        default=["wiki", "wiki_qwen", "conflicts"],
        choices=list(SOURCES.keys()),
    )
    ap.add_argument("--per-source", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default="runs/judge_audit/audit_template.tsv")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    audit_rows: list[dict] = []
    audit_id = 1
    for src in args.sources:
        path = Path(SOURCES[src])
        if not path.exists():
            print(f"[audit] skip {src}: {path} not found")
            continue
        rows = _load(path)
        picked = _stratified_sample(rows, args.per_source, rng)
        print(
            f"[audit] {src}: {len(rows)} total -> sampled {len(picked)} "
            f"(labels: {sorted(set(r['label'] for r in picked))})"
        )
        for r in picked:
            qid = r.get("question_id") or r.get("instance_id") or ""
            question = r.get("question", "") or ""
            response = r.get("response", "") or ""
            audit_rows.append(
                {
                    "audit_id": audit_id,
                    "source": src,
                    "instance_or_qid": qid,
                    "condition": r.get("condition", ""),
                    "judge_label": r.get("label", ""),
                    "human_label": "",
                    "question": question.replace("\n", " ").replace("\t", " "),
                    "response_excerpt": response[:800].replace("\n", " ").replace("\t", " "),
                    "notes": "",
                }
            )
            audit_id += 1

    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "audit_id",
                "source",
                "instance_or_qid",
                "condition",
                "judge_label",
                "human_label",
                "question",
                "response_excerpt",
                "notes",
            ],
            delimiter="\t",
        )
        w.writeheader()
        for row in audit_rows:
            w.writerow(row)
    print(f"[audit] wrote {len(audit_rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
