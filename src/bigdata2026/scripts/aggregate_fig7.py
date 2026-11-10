"""Aggregate downstream RAG-QA results into Fig.7 / Table 7.

Reads ``runs/downstream_qa_wiki/judged.jsonl`` and produces:

  - ``runs/downstream_qa_wiki/summary.json`` : full per-condition breakdown
  - ``runs/fig7_table.md`` : markdown table for the paper

Headline metric per condition: ``ACK_BOTH`` rate (the model acknowledges
the contradiction). Secondary metrics: ABSTAIN rate, single-answer rate.
The detector policies use ``tag`` or ``remove`` only for pairs selected by the
endpoint-disjoint M5 evaluation; unselected pairs retain the vanilla answer.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ("ACK_BOTH", "ANSWER_1", "ANSWER_2", "ABSTAIN", "OTHER")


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


def _load_detector_flags(path: Path) -> dict[str, bool]:
    flags: dict[str, bool] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        a, b = str(row["a"]), str(row["b"])
        pa, pb = a.split(":"), b.split(":")
        if (
            len(pa) >= 3 and len(pb) >= 3
            and pa[0] == pb[0] == "wc" and pa[1] == pb[1]
            and {pa[2], pb[2]} == {"A", "B"}
        ):
            flags[f"wc:{pa[1]}"] = bool(row.get("predicted", False))
    return flags


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--judged",
        default="runs/downstream_qa_wiki/judged.jsonl",
    )
    ap.add_argument(
        "--summary",
        default="runs/downstream_qa_wiki/summary.json",
    )
    ap.add_argument(
        "--table",
        default="runs/fig7_table.md",
    )
    ap.add_argument(
        "--detector-predictions",
        default="runs/m5_wiki/endpoint_disjoint_predictions.jsonl",
    )
    args = ap.parse_args()

    rows: list[dict] = []
    for line in Path(args.judged).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))

    detector_flags = _load_detector_flags(Path(args.detector_predictions))
    by_cond: dict[str, list[dict]] = defaultdict(list)
    by_cond_flagged: dict[str, list[dict]] = defaultdict(list)
    by_cond_unflagged: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        c = r["condition"]
        by_cond[c].append(r)
        r["m5_flagged"] = detector_flags.get(str(r["question_id"]), False)
        if r["m5_flagged"]:
            by_cond_flagged[c].append(r)
        else:
            by_cond_unflagged[c].append(r)

    by_question = {
        (str(row["question_id"]), str(row["condition"])): row for row in rows
    }
    question_ids = sorted({str(row["question_id"]) for row in rows})
    detector_policies: dict[str, dict] = {}
    for intervention in ("tag", "remove"):
        policy_rows = []
        for question_id in question_ids:
            condition = intervention if detector_flags.get(question_id, False) else "vanilla"
            row = by_question.get((question_id, condition))
            if row is not None:
                policy_rows.append(row)
        detector_policies[intervention] = _summary_for(policy_rows)

    summary = {
        "total_instances": len({r["question_id"] for r in rows}),
        "detector_flagged_instances": sum(
            detector_flags.get(question_id, False) for question_id in question_ids
        ),
        "detector_policies": detector_policies,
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
    Path(args.summary).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Fig.7 Downstream RAG-QA on WikiContradict",
        "",
        "Acknowledged-contradiction rate (ACK_BOTH) and supporting label rates",
        "for each detector intervention. `vanilla` = no detector; `remove`/`tag`",
        "= prompts applied to every known-positive pair (diagnostics); detector",
        "policies apply the intervention only to selected pairs and otherwise",
        "retain vanilla; `oracle` = gold conflict",
        "annotation passed to the answerer.",
        "",
        "## All instances",
        "",
        "| Condition | n | ACK_BOTH | ANSWER_1 | ANSWER_2 | ABSTAIN | OTHER |",
        "|---|---|---|---|---|---|---|",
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
            f"| {c} | {n} | {r['ACK_BOTH']:.3f} | {r['ANSWER_1']:.3f} | "
            f"{r['ANSWER_2']:.3f} | {r['ABSTAIN']:.3f} | {r['OTHER']:.3f} |"
        )

    lines += [
        "",
        "## Detector policies (intervene only on selected pairs)",
        "",
        "| Policy | n | ACK_BOTH | ANSWER_1 | ANSWER_2 | ABSTAIN | OTHER |",
        "|---|---|---|---|---|---|---|",
    ]
    for intervention in ("tag", "remove"):
        s = summary["detector_policies"][intervention]
        r = s["rates"]
        lines.append(
            f"| {intervention} selected pairs | {s['n']} | {r['ACK_BOTH']:.3f} | "
            f"{r['ANSWER_1']:.3f} | {r['ANSWER_2']:.3f} | "
            f"{r['ABSTAIN']:.3f} | {r['OTHER']:.3f} |"
        )

    lines += [
        "",
        "## Detector-selected subset",
        "",
        "| Condition | n | ACK_BOTH | ANSWER_1 | ANSWER_2 | ABSTAIN | OTHER |",
        "|---|---|---|---|---|---|---|",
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
            f"| {c} | {n} | {r['ACK_BOTH']:.3f} | {r['ANSWER_1']:.3f} | "
            f"{r['ANSWER_2']:.3f} | {r['ABSTAIN']:.3f} | {r['OTHER']:.3f} |"
        )

    Path(args.table).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[fig7] wrote {args.summary} and {args.table}")
    print(json.dumps(summary["conditions"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
