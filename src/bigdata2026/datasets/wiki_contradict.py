"""WikiContradict loader.

Expects a JSONL file with rows of either of these shapes:

  {"id_a": "...", "text_a": "...", "id_b": "...", "text_b": "...", "label": "contradiction"}

or a record-list form:

  {"id": "...", "text": "...", "contradicts": ["other_id", ...]}

Both forms are accepted.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..schemas import ContradictionPair, Dataset, Record


def load_wiki_contradict(path: str | Path) -> Dataset:
    path = Path(path)
    records: dict[str, Record] = {}
    pairs: set[frozenset[str]] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if "id_a" in row and "id_b" in row:
                for side in ("a", "b"):
                    rid = str(row[f"id_{side}"])
                    if rid not in records:
                        records[rid] = Record(id=rid, text=row[f"text_{side}"])
                if str(row.get("label", "")).lower().startswith("contradict"):
                    pairs.add(frozenset({str(row["id_a"]), str(row["id_b"])}))
            else:
                rid = str(row["id"])
                if rid not in records:
                    records[rid] = Record(id=rid, text=row["text"])
                for other in row.get("contradicts", []) or []:
                    pairs.add(frozenset({rid, str(other)}))
    gold = [ContradictionPair(id_a=a, id_b=b, source="gold") for a, b in (tuple(p) for p in pairs)]
    return Dataset(name=f"wiki_contradict::{path.stem}", records=list(records.values()), gold_pairs=gold)
