"""ContraDoc loader.

Expects a JSONL file with rows of the form:
{"id": "...", "text": "...", "contradicts": ["other_id_1", ...]}

Each contradicting link becomes one ContradictionPair.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..schemas import ContradictionPair, Dataset, Record


def load_contradoc(path: str | Path) -> Dataset:
    path = Path(path)
    records: list[Record] = []
    pairs: set[frozenset[str]] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rid = str(row["id"])
            records.append(
                Record(
                    id=rid,
                    text=row["text"],
                    meta={k: v for k, v in row.items() if k not in {"id", "text", "contradicts"}},
                )
            )
            for other in row.get("contradicts", []) or []:
                pairs.add(frozenset({rid, str(other)}))
    gold = [ContradictionPair(id_a=a, id_b=b, source="gold") for a, b in (tuple(p) for p in pairs)]
    return Dataset(name=f"contradoc::{path.stem}", records=records, gold_pairs=gold)
