"""CONFLICTS (DRAGged into Conflicts, arXiv 2025) loader — pairwise schema.

This loader expects a pre-converted JSONL produced by
``scripts/convert_conflicts_to_pairs.py``. The source dataset is query-time
(query + ranked passages with conflict-type labels per passage pair), so the
conversion script must enumerate gold conflict pairs of passages per query and
emit one row per passage:

  {"id": "<query_id>:<passage_id>", "text": "...",
   "query_id": "...", "conflict_type": "..." | null, "meta": {...}}

with a separate header line for gold pairs:

  {"_gold": [{"id_a": "...", "id_b": "...", "conflict_type": "..."}]}

If the header is absent, gold pairs are reconstructed from ``contradicts`` on
each record (same convention as ContraDoc/WikiContradict).
"""

from __future__ import annotations

import json
from pathlib import Path

from ..schemas import ContradictionPair, Dataset, Record


def load_conflicts(path: str | Path) -> Dataset:
    path = Path(path)
    records: dict[str, Record] = {}
    pairs: set[frozenset[str]] = set()
    types: dict[frozenset[str], str] = {}

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if "_gold" in row:
                for g in row["_gold"]:
                    key = frozenset({str(g["id_a"]), str(g["id_b"])})
                    pairs.add(key)
                    if g.get("conflict_type"):
                        types[key] = str(g["conflict_type"])
                continue
            rid = str(row["id"])
            if rid not in records:
                records[rid] = Record(
                    id=rid,
                    text=row["text"],
                    meta={
                        k: v
                        for k, v in row.items()
                        if k not in {"id", "text", "contradicts"}
                    },
                )
            for other in row.get("contradicts", []) or []:
                key = frozenset({rid, str(other)})
                pairs.add(key)

    gold: list[ContradictionPair] = []
    for p in pairs:
        a, b = tuple(p)
        gp = ContradictionPair(id_a=a, id_b=b, source="gold")
        # NOTE: ContradictionPair is intentionally minimal; conflict_type
        # is recoverable from the per-record meta (records on both sides
        # share the same instance_id and conflict_type).
        gold.append(gp)
    return Dataset(
        name=f"conflicts::{path.stem}", records=list(records.values()), gold_pairs=gold
    )
