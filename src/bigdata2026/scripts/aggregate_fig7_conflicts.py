"""Aggregate downstream RAG-QA on CONFLICTS into a Fig.7-extension table.

Reads ``runs/downstream_qa_conflicts/judged.jsonl`` and writes:

  - ``runs/downstream_qa_conflicts/summary.json``
  - ``runs/fig7_conflicts_table.md``

Headline metric: ``ACK_CONFLICT`` rate per condition. Splits by
``m5_flagged`` so that ``remove``/``tag`` impact is reported on the subset
where the detector actually fires.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ("ACK_CONFLICT", "ASSERT_SINGLE", "ABSTAIN", "OTHER")


def _summary_for(items: list[dict]) -> dict:
    n = len(items)
    if n == 0:
        return {"n": 0, "counts": {lab: 0 for lab in LABELS}, "rates": {lab: 0.0 for lab in LABELS}}
    c = Counter(it.get("label", "OTHER") for it in items)
    return {
        "n": n,
        "counts": {lab: int(c.get(lab, 0)) for lab in LABELS},
        "rates": {lab: c.get(lab, 0) / n for lab in LABELS},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judged", default="runs/downstream_qa_conflicts/judged.jsonl")
    ap.add_argument("--summary", default="runs/downstream_qa_conflicts/summary.json")
    ap.add_argument("--table", default="runs/fig7_conflicts_table.md")
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.judged).read_text(encoding="utf-8").splitlines() if l.strip()]
    by_cond: dict[str, list[dict]] = defaultdict(list)
    by_cond_flagged: dict[str, list[dict]] = defaultdict(list)
    by_cond_unflagged: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        c = r["condition"]
        by_cond[c].append(r)
        (by_cond_flagged if r.get("m5_flagged") else by_cond_unflagged)[c].append(r)

    summary = {
        "total_instances": len({r["instance_id"] for r in rows}),
        "conditions": {
            c: {
                "all": _summary_for(by_cond[c]),
                "m5_flagged_only": _summary_for(by_cond_flagged[c]),
                "m5_unflagged_only": _summary_for(by_cond_unflagged[c]),
            }
            for c in sorted(by_cond)
        },
    }
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Fig.7 Downstream RAG-QA on CONFLICTS (positive instances)",
        "",
        "ACK_CONFLICT rate measures whether the answerer surfaces the",
        "passage-level disagreement. `vanilla` = all retrieved passages,",
        "`remove`/`tag` = M5 intervention, `oracle` = gold conflict",
        "annotation passed to the answerer.",
        "",
        "## All positive instances",
        "",
        "| Condition | n | ACK_CONFLICT | ASSERT_SINGLE | ABSTAIN | OTHER |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for c in ("vanilla", "remove", "tag", "oracle"):
        if c not in summary["conditions"]:
            continue
        s = summary["conditions"][c]["all"]
        n = s["n"]
        if n == 0:
            continue
        r = s["rates"]
        lines.append(
            f"| {c} | {n} | {r['ACK_CONFLICT']:.3f} | {r['ASSERT_SINGLE']:.3f} | "
            f"{r['ABSTAIN']:.3f} | {r['OTHER']:.3f} |"
        )

    lines += [
        "",
        "## M5-flagged subset (where detector intervenes)",
        "",
        "| Condition | n | ACK_CONFLICT | ASSERT_SINGLE | ABSTAIN | OTHER |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for c in ("vanilla", "remove", "tag", "oracle"):
        if c not in summary["conditions"]:
            continue
        s = summary["conditions"][c]["m5_flagged_only"]
        n = s["n"]
        if n == 0:
            continue
        r = s["rates"]
        lines.append(
            f"| {c} | {n} | {r['ACK_CONFLICT']:.3f} | {r['ASSERT_SINGLE']:.3f} | "
            f"{r['ABSTAIN']:.3f} | {r['OTHER']:.3f} |"
        )

    Path(args.table).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[fig7-conflicts] wrote {args.summary} and {args.table}")
    print(json.dumps(summary["conditions"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
