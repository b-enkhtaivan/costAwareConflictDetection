"""Aggregate LightGBM feature-importance (gain) across datasets into Table 2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs",
        nargs="*",
        default=[
            "wiki:runs/m5_wiki/feature_importance.json",
            "contradoc:runs/m5_contradoc/feature_importance.json",
            "vitaminc:runs/m5_vitaminc/feature_importance.json",
            "conflicts:runs/m5_conflicts/feature_importance.json",
        ],
    )
    ap.add_argument("--output", default="runs/feature_importance_table.md")
    args = ap.parse_args()

    cols: list[tuple[str, dict[str, float]]] = []
    feats: list[str] = []
    for spec in args.runs:
        name, path = spec.split(":", 1)
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if not feats:
            feats = list(d.keys())
        cols.append((name, d))

    lines = ["# Feature importance (LightGBM gain) — Table 2\n"]
    header = "| Feature | " + " | ".join(f"{n} (raw)" for n, _ in cols) + " | " + " | ".join(f"{n} (norm %)" for n, _ in cols) + " |"
    sep = "|---" + "|---:" * (2 * len(cols)) + "|"
    lines.append(header)
    lines.append(sep)
    totals = {n: sum(d.values()) or 1.0 for n, d in cols}
    # Sort by VitaminC norm desc, since that's the largest run.
    order_dict = dict(cols).get(cols[-1][0], {})
    feats_sorted = sorted(feats, key=lambda f: -order_dict.get(f, 0.0))
    for f in feats_sorted:
        raws = [f"{d.get(f,0.0):.1f}" for _, d in cols]
        norms = [f"{100.0*d.get(f,0.0)/totals[n]:.2f}" for n, d in cols]
        lines.append(f"| `{f}` | " + " | ".join(raws) + " | " + " | ".join(norms) + " |")
    # NLI subtotal
    nli_keys = [f for f in feats if f.startswith("nli_")]
    nli_norms = [
        f"{100.0*sum(d.get(k,0.0) for k in nli_keys)/totals[n]:.2f}"
        for n, d in cols
    ]
    lines.append("| **NLI subtotal** | " + " | ".join("—" for _ in cols) + " | " + " | ".join(f"**{x}**" for x in nli_norms) + " |")

    out_text = "\n".join(lines) + "\n"
    Path(args.output).write_text(out_text, encoding="utf-8")
    print(out_text)
    print(f"[fi] wrote {args.output}")


if __name__ == "__main__":
    main()
