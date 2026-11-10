"""Convert raw CONFLICTS (DRAGged into Conflicts) into pairwise JSONL.

Source: ``data/raw/conflicts.jsonl`` downloaded from
``https://github.com/google-research-datasets/rag_conflicts``.

Each raw instance has the shape::

    {"source": "...", "question": "...",
     "search_results": [{"title", "url", "snippet", "date",
                         "response_str", "short_text"}, ...],
     "conflict_type": "<one of 5>",
     "correct_answer": "..."}

CONFLICTS is annotated at the **instance level** (one ``conflict_type`` per
query, not per pair of passages). For our pairwise contradiction-detection
benchmark we therefore:

  * emit one record per passage (id ``cf:{instance_idx}:p{passage_idx}``),
    carrying ``instance_id`` and ``conflict_type`` in meta so the trainer
    can group by instance for cross-validation and aggregate to
    instance-level F1;
  * mark all within-instance passage pairs as weak-positive gold when
    ``conflict_type`` indicates a real conflict
    (``Conflicting opinions and research outcomes`` /
    ``Conflict due to outdated information`` /
    ``Conflict due to misinformation``), and leave the other two types
    (``No conflict`` / ``Complementary information``) without gold pairs.

The resulting JSONL is consumed by ``datasets/conflicts.py`` and is
compatible with ``candidate_gen.within_group`` (group_key="instance_id").
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

POSITIVE_TYPES = {
    "Conflicting opinions and research outcomes",
    "Conflict due to outdated information",
    "Conflict due to misinformation",
}


def _passage_text(sr: dict) -> str:
    return (sr.get("short_text") or sr.get("snippet") or sr.get("response_str") or "").strip()


def convert(src: Path, dst: Path, max_passages_per_instance: int = 20) -> None:
    n_records = 0
    n_instances = 0
    n_positive = 0
    n_gold_pairs = 0
    gold_pairs: list[dict] = []
    record_lines: list[str] = []

    with src.open("r", encoding="utf-8") as f:
        for inst_idx, line in enumerate(f):
            if not line.strip():
                continue
            inst = json.loads(line)
            conflict_type = inst.get("conflict_type") or ""
            is_positive = conflict_type in POSITIVE_TYPES
            n_instances += 1
            n_positive += int(is_positive)

            instance_id = f"cf:{inst_idx}"
            passages = inst.get("search_results") or []
            kept_ids: list[str] = []
            for j, sr in enumerate(passages[:max_passages_per_instance]):
                text = _passage_text(sr)
                if not text:
                    continue
                rid = f"{instance_id}:p{j}"
                kept_ids.append(rid)
                rec = {
                    "id": rid,
                    "text": text,
                    "instance_id": instance_id,
                    "conflict_type": conflict_type,
                    "is_positive_instance": is_positive,
                    "passage_idx": j,
                    "question": inst.get("question"),
                    "source": inst.get("source"),
                    "url": sr.get("url"),
                    "title": sr.get("title"),
                    "date": sr.get("date"),
                    "correct_answer": inst.get("correct_answer"),
                }
                record_lines.append(json.dumps(rec, ensure_ascii=False))
                n_records += 1

            if is_positive and len(kept_ids) >= 2:
                for i in range(len(kept_ids)):
                    for k in range(i + 1, len(kept_ids)):
                        gold_pairs.append(
                            {
                                "id_a": kept_ids[i],
                                "id_b": kept_ids[k],
                                "conflict_type": conflict_type,
                                "instance_id": instance_id,
                            }
                        )
                        n_gold_pairs += 1

    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        # Header line with all gold pairs (weak per-pair labels derived from
        # the instance-level conflict_type).
        f.write(json.dumps({"_gold": gold_pairs}, ensure_ascii=False) + "\n")
        for line in record_lines:
            f.write(line + "\n")

    print(
        f"[conflicts] {n_instances} instances ({n_positive} positive) -> "
        f"{n_records} passage records, {n_gold_pairs} weak-positive pairs"
    )
    print(f"[conflicts] wrote {dst}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src",
        default="data/raw/conflicts.jsonl",
        help="Raw CONFLICTS jsonl from the google-research-datasets repo.",
    )
    ap.add_argument(
        "--dst",
        default="data/conflicts.jsonl",
        help="Output pairwise jsonl consumed by datasets/conflicts.py.",
    )
    ap.add_argument(
        "--max-passages-per-instance",
        type=int,
        default=20,
        help="Truncate the search_results list per instance (raw max is 20).",
    )
    args = ap.parse_args()
    convert(Path(args.src), Path(args.dst), args.max_passages_per_instance)


if __name__ == "__main__":
    main()
