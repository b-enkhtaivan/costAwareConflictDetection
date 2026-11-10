"""VitaminC loader (NAACL 2021) — claim/evidence pairs.

VitaminC labels each (claim, evidence) pair with SUPPORTS / REFUTES / NEI.
We treat REFUTES pairs as positive contradictions; SUPPORTS / NEI pairs are
emitted as records only and become negatives at candidate-generation time.

Expected JSONL row (matches the HuggingFace ``tals/vitaminc`` schema after
flattening; the fetch script normalizes it):

  {"id": "<unique>", "claim": "...", "evidence": "...", "label": "REFUTES" | ...,
   "page": "...", "case_id": "..."}
"""

from __future__ import annotations

import json
from pathlib import Path

from ..schemas import ContradictionPair, Dataset, Record


def load_vitaminc(path: str | Path) -> Dataset:
    path = Path(path)
    records: dict[str, Record] = {}
    pairs: set[frozenset[str]] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            uid = str(row["id"])
            cid = f"c:{uid}"
            eid = f"e:{uid}"
            records.setdefault(
                cid,
                Record(
                    id=cid,
                    text=row["claim"],
                    meta={"kind": "claim", "page": row.get("page")},
                ),
            )
            records.setdefault(
                eid,
                Record(
                    id=eid,
                    text=row["evidence"],
                    meta={"kind": "evidence", "page": row.get("page")},
                ),
            )
            if str(row.get("label", "")).upper() == "REFUTES":
                pairs.add(frozenset({cid, eid}))
    gold = [
        ContradictionPair(id_a=a, id_b=b, source="gold")
        for a, b in (tuple(p) for p in pairs)
    ]
    return Dataset(
        name=f"vitaminc::{path.stem}",
        records=list(records.values()),
        gold_pairs=gold,
    )
