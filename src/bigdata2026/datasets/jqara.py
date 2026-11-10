"""JQaRA-based pseudo-DB loader.

JQaRA (Japanese Question Answering with Retrieval Augmentation,
``hotchpotch/JQaRA``) is the source dataset used in the 国内大会 paper.
Although JQaRA is originally a QA + retrieval benchmark, the paper repurposes
its corpus side as a pseudo retrieval DB and adds LLM-generated perturbations
to create contradiction pairs (e.g. JQaRA-500 = 250 originals + 250
perturbed variants).

This loader accepts an already-prepared CSV/JSONL with columns:
  id, text, file_name (optional),
  orig_id (optional; set on perturbed records to point back to the original)

The original / perturbed pair is treated as the gold contradiction.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from ..schemas import ContradictionPair, Dataset, Record


def load_jqara(path: str | Path) -> Dataset:
    path = Path(path)
    records: list[Record] = []
    pair_links: dict[str, str] = {}  # perturbed_id -> orig_id

    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                _ingest_row(row, records, pair_links)
    elif path.suffix == ".csv":
        with path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                _ingest_row(row, records, pair_links)
    else:
        raise ValueError(f"Unsupported JQaRA file type: {path.suffix}")

    gold = [
        ContradictionPair(id_a=p, id_b=o, source="gold")
        for p, o in pair_links.items()
    ]
    return Dataset(name=f"jqara::{path.stem}", records=records, gold_pairs=gold)


def _ingest_row(
    row: dict,
    records: list[Record],
    pair_links: dict[str, str],
) -> None:
    rid = str(row["id"])
    records.append(
        Record(
            id=rid,
            text=row["text"],
            file_name=row.get("file_name") or None,
            meta={
                k: v
                for k, v in row.items()
                if k not in {"id", "text", "file_name", "orig_id"}
            },
        )
    )
    orig_id = row.get("orig_id")
    if orig_id:
        pair_links[rid] = str(orig_id)
