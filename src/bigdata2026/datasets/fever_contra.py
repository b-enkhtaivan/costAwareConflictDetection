"""FEVER contradiction-subset loader.

Filters FEVER claim/evidence pairs labeled REFUTES and treats each
(claim, evidence) pair as a contradiction record pair.

Expects a JSONL file with rows:
  {"claim_id": "...", "claim": "...", "evidence_id": "...", "evidence": "...", "label": "REFUTES"}
"""

from __future__ import annotations

import json
from pathlib import Path

from ..schemas import ContradictionPair, Dataset, Record


def load_fever_contra(path: str | Path) -> Dataset:
    path = Path(path)
    records: dict[str, Record] = {}
    pairs: set[frozenset[str]] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            cid = f"c:{row['claim_id']}"
            eid = f"e:{row['evidence_id']}"
            records.setdefault(cid, Record(id=cid, text=row["claim"], meta={"kind": "claim"}))
            records.setdefault(eid, Record(id=eid, text=row["evidence"], meta={"kind": "evidence"}))
            if str(row.get("label", "")).upper() == "REFUTES":
                pairs.add(frozenset({cid, eid}))
    gold = [ContradictionPair(id_a=a, id_b=b, source="gold") for a, b in (tuple(p) for p in pairs)]
    return Dataset(name=f"fever_contra::{path.stem}", records=list(records.values()), gold_pairs=gold)
