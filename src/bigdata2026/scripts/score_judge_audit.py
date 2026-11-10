"""Compute Cohen's kappa between human labels and judge labels from an audit TSV.

Reads the TSV produced by ``sample_judge_audit.py`` after a human has
filled in the ``human_label`` column, then reports:
    - overall agreement
    - Cohen's kappa (overall, per source)
    - per-class precision/recall using human labels as gold
    - the full confusion matrix
Outputs JSON to ``runs/judge_audit/kappa.json`` and a markdown table to
``runs/judge_audit/kappa.md``.

Rows with empty ``human_label`` are skipped and counted as "not yet reviewed".
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.metrics import (
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
)


def _load(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _kappa_report(human: list[str], judge: list[str]) -> dict:
    if not human:
        return {"n": 0}
    labels = sorted(set(human) | set(judge))
    cm = confusion_matrix(human, judge, labels=labels)
    kappa = cohen_kappa_score(human, judge, labels=labels)
    agree = sum(h == j for h, j in zip(human, judge)) / len(human)
    report = classification_report(
        human, judge, labels=labels, output_dict=True, zero_division=0
    )
    return {
        "n": len(human),
        "agreement": agree,
        "cohen_kappa": kappa,
        "labels": labels,
        "confusion": cm.tolist(),
        "per_class": {
            lbl: {
                "precision": report[lbl]["precision"],
                "recall": report[lbl]["recall"],
                "f1": report[lbl]["f1-score"],
                "support_human": int(report[lbl]["support"]),
            }
            for lbl in labels
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="runs/judge_audit/audit_template.tsv")
    ap.add_argument("--output-json", default="runs/judge_audit/kappa.json")
    ap.add_argument("--output-md", default="runs/judge_audit/kappa.md")
    args = ap.parse_args()

    rows = _load(Path(args.input))
    reviewed = [r for r in rows if r.get("human_label", "").strip()]
    unreviewed = len(rows) - len(reviewed)
    print(f"[kappa] {len(reviewed)}/{len(rows)} reviewed ({unreviewed} pending)")
    if not reviewed:
        print("[kappa] nothing to score yet")
        return

    overall = _kappa_report(
        [r["human_label"].strip() for r in reviewed],
        [r["judge_label"].strip() for r in reviewed],
    )

    per_source: dict[str, dict] = {}
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in reviewed:
        by_src[r["source"]].append(r)
    for src, rs in by_src.items():
        per_source[src] = _kappa_report(
            [r["human_label"].strip() for r in rs],
            [r["judge_label"].strip() for r in rs],
        )

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "n_total": len(rows),
                "n_reviewed": len(reviewed),
                "overall": overall,
                "per_source": per_source,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    lines = [
        "# Judge audit — Cohen's kappa\n",
        f"Reviewed: **{len(reviewed)} / {len(rows)}** "
        f"({unreviewed} pending)\n",
        "## Overall agreement\n",
        f"- n = {overall['n']}",
        f"- agreement = {overall['agreement']:.3f}",
        f"- Cohen's kappa = **{overall['cohen_kappa']:.3f}**\n",
        "## Per source",
        "",
        "| Source | n | agreement | Cohen's kappa |",
        "|---|---:|---:|---:|",
    ]
    for src in sorted(per_source.keys()):
        s = per_source[src]
        lines.append(
            f"| {src} | {s['n']} | {s['agreement']:.3f} | {s['cohen_kappa']:.3f} |"
        )
    lines.append("")
    lines.append("## Confusion matrix (rows = human, cols = judge)\n")
    labels = overall["labels"]
    lines.append("| | " + " | ".join(labels) + " |")
    lines.append("|---" * (len(labels) + 1) + "|")
    for i, lbl in enumerate(labels):
        lines.append(
            f"| **{lbl}** | "
            + " | ".join(str(overall["confusion"][i][j]) for j in range(len(labels)))
            + " |"
        )
    lines.append("")
    lines.append("## Per-class precision/recall (human = gold)\n")
    lines.append("| Label | support_human | precision | recall | F1 |")
    lines.append("|---|---:|---:|---:|---:|")
    for lbl, m in overall["per_class"].items():
        lines.append(
            f"| {lbl} | {m['support_human']} | {m['precision']:.3f} | "
            f"{m['recall']:.3f} | {m['f1']:.3f} |"
        )
    Path(args.output_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[kappa] wrote {out_json} and {args.output_md}")
    print(
        f"[kappa] overall kappa = {overall['cohen_kappa']:.3f}, "
        f"agreement = {overall['agreement']:.3f}"
    )


if __name__ == "__main__":
    main()
