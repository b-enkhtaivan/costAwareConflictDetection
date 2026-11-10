"""Failure-case extraction for qualitative analysis (D15).

Sample up to N false positives and N false negatives from a run and write
them to a JSONL ready for two annotators to label independently.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from ..schemas import ContradictionPair, Dataset


def _norm_pair(p: ContradictionPair) -> frozenset[str]:
    return frozenset({p.id_a, p.id_b})


def sample_failures(
    dataset: Dataset,
    predicted: list[ContradictionPair],
    out_path: str | Path,
    n_per_class: int = 50,
    seed: int = 0,
) -> dict:
    rng = random.Random(seed)
    rec_by_id = {r.id: r for r in dataset.records}
    pred_set = {_norm_pair(p) for p in predicted}
    gold_set = {_norm_pair(p) for p in dataset.gold_pairs}

    fps = list(pred_set - gold_set)
    fns = list(gold_set - pred_set)
    rng.shuffle(fps)
    rng.shuffle(fns)
    fps = fps[:n_per_class]
    fns = fns[:n_per_class]

    rows: list[dict] = []
    for pair in fps:
        a, b = tuple(pair)
        rows.append(
            {
                "kind": "FP",
                "id_a": a,
                "id_b": b,
                "text_a": rec_by_id[a].text,
                "text_b": rec_by_id[b].text,
                "annotator_A_label": None,
                "annotator_B_label": None,
                "notes": "",
            }
        )
    for pair in fns:
        a, b = tuple(pair)
        rows.append(
            {
                "kind": "FN",
                "id_a": a,
                "id_b": b,
                "text_a": rec_by_id[a].text,
                "text_b": rec_by_id[b].text,
                "annotator_A_label": None,
                "annotator_B_label": None,
                "notes": "",
            }
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows),
        encoding="utf-8",
    )
    return {"n_fp": len(fps), "n_fn": len(fns), "out_path": str(out_path)}
