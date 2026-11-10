"""ECON (Evidence Conflict) loader.

Expects a JSONL file with rows:
  {"id": "...", "text": "...", "conflict_group": "g1"}

All records sharing the same non-null conflict_group are pairwise
contradiction gold pairs.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

from ..schemas import ContradictionPair, Dataset, Record


def load_econ(path: str | Path) -> Dataset:
    path = Path(path)
    records: list[Record] = []
    groups: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rid = str(row["id"])
            records.append(Record(id=rid, text=row["text"], meta={"conflict_group": row.get("conflict_group")}))
            g = row.get("conflict_group")
            if g:
                groups.setdefault(str(g), []).append(rid)
    pairs: set[frozenset[str]] = set()
    for ids in groups.values():
        for a, b in combinations(ids, 2):
            pairs.add(frozenset({a, b}))
    gold = [ContradictionPair(id_a=a, id_b=b, source="gold") for a, b in (tuple(p) for p in pairs)]
    return Dataset(name=f"econ::{path.stem}", records=records, gold_pairs=gold)
