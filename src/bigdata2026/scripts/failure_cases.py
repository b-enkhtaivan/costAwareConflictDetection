"""Failure case picking (FP50 + FN50) from M5 OOF predictions.

For each dataset:
  * FP50 = highest p_oof rows with label=0 (false positives the filter is most
    confident about — these are the "looks-like-a-contradiction-but-isn't"
    failure mode).
  * FN50 = lowest p_oof rows with label=1 (false negatives the filter is most
    confident are not contradictions — these are the gold pairs we miss).

Selection uses the OOF probability under the operating tau from
``runs/{name}/sweep_summary.json`` (best ``m5_only.f1`` or, for VitaminC, the
flat ``f1``).  Decisions are then ``p_oof >= tau``.  We report both the strict
(predicted-vs-label) confusion buckets and rank by the most-confident wrong
direction so the resulting list is dominated by genuinely high-confidence
errors, not borderline cases.

Outputs per dataset under ``runs/failure_cases/{name}/``:
  fp50.jsonl    — top-50 FP (a, b, label, p_oof, features, text_a, text_b, meta)
  fn50.jsonl    — top-50 FN
  summary.json  — per-dataset counts (n_fp, n_fn, total_pairs)
  table.md      — human-skimmable preview (top-10 per bucket, text truncated)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from bigdata2026.runner import _load_dataset
from bigdata2026.schemas import RunConfig


def _load_features(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _best_tau(summary: dict) -> float:
    """Pick the operating tau used for the Fig.4 row of this dataset."""
    res = summary.get("results", [])
    if not res:
        return 0.5
    first = res[0]
    if "m5_only" in first:
        return float(max(res, key=lambda r: r["m5_only"]["f1"])["threshold"])
    if "f1" in first:
        return float(max(res, key=lambda r: r["f1"])["threshold"])
    return 0.5


def _truncate(s: str, n: int = 240) -> str:
    s = (s or "").replace("\n", " ").strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def _emit(
    rows: list[dict],
    records_by_id: dict,
    out_path: Path,
    top: int = 50,
) -> list[dict]:
    out = rows[:top]
    with out_path.open("w", encoding="utf-8") as f:
        for r in out:
            a, b = r["a"], r["b"]
            ra = records_by_id.get(a)
            rb = records_by_id.get(b)
            row = {
                "a": a,
                "b": b,
                "label": r["label"],
                "p_oof": r["p_oof"],
                "features": r.get("features", {}),
                "text_a": (ra.text if ra is not None else ""),
                "text_b": (rb.text if rb is not None else ""),
                "meta_a": (ra.meta if ra is not None else {}),
                "meta_b": (rb.meta if rb is not None else {}),
                "judge_yes": r.get("judge_yes"),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


def _md_table(title: str, rows: list[dict], records_by_id: dict, top: int = 10) -> list[str]:
    lines = [f"### {title} (top {min(top, len(rows))} of {len(rows)})", ""]
    lines.append("| # | p_oof | label | a | b | text_a (240ch) | text_b (240ch) |")
    lines.append("|---:|---:|---:|---|---|---|---|")
    for i, r in enumerate(rows[:top], 1):
        ra = records_by_id.get(r["a"])
        rb = records_by_id.get(r["b"])
        ta = _truncate(ra.text if ra is not None else "", 240)
        tb = _truncate(rb.text if rb is not None else "", 240)
        # escape pipes for markdown
        ta = ta.replace("|", "\\|")
        tb = tb.replace("|", "\\|")
        lines.append(
            f"| {i} | {r['p_oof']:.4f} | {r['label']} | `{r['a']}` | `{r['b']}` | {ta} | {tb} |"
        )
    lines.append("")
    return lines


def run(spec: str, out_root: Path) -> dict:
    name, m5_dir, cfg_path = spec.split(":", 2)
    m5_dir_p = Path(m5_dir)
    cfg_p = Path(cfg_path)
    feats = _load_features(m5_dir_p / "features.jsonl")
    summary = json.loads((m5_dir_p / "sweep_summary.json").read_text(encoding="utf-8"))
    tau = _best_tau(summary)

    # Load dataset records for textual context.
    if name == "vitaminc":
        # VitaminC has no RunConfig wrapper; load via the natural-pair loader.
        from bigdata2026.datasets.vitaminc import load_vitaminc

        ds = load_vitaminc(cfg_path)
    else:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = RunConfig(**yaml.safe_load(f))
        ds = _load_dataset(cfg.dataset)
    records_by_id = {r.id: r for r in ds.records}

    # FP: label==0 ordered by descending p_oof (most confident wrongly-positive).
    fps = sorted([r for r in feats if r["label"] == 0], key=lambda r: -r["p_oof"])
    # FN: label==1 ordered by ascending p_oof (most confident wrongly-negative).
    fns = sorted([r for r in feats if r["label"] == 1], key=lambda r: r["p_oof"])

    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    top_fp = _emit(fps, records_by_id, out_dir / "fp50.jsonl", top=50)
    top_fn = _emit(fns, records_by_id, out_dir / "fn50.jsonl", top=50)

    # Counts at the operating tau.
    n_pred_pos = sum(1 for r in feats if r["p_oof"] >= tau)
    n_actual_fp = sum(1 for r in feats if r["p_oof"] >= tau and r["label"] == 0)
    n_actual_fn = sum(1 for r in feats if r["p_oof"] < tau and r["label"] == 1)
    n_pos_gold = sum(1 for r in feats if r["label"] == 1)
    summary_out = {
        "name": name,
        "operating_tau": tau,
        "n_pairs_total": len(feats),
        "n_gold_positive": n_pos_gold,
        "n_predicted_positive_at_tau": n_pred_pos,
        "n_fp_at_tau": n_actual_fp,
        "n_fn_at_tau": n_actual_fn,
        "top50_fp_p_range": [top_fp[-1]["p_oof"], top_fp[0]["p_oof"]] if top_fp else None,
        "top50_fn_p_range": [top_fn[0]["p_oof"], top_fn[-1]["p_oof"]] if top_fn else None,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md = [
        f"# Failure cases — {name}",
        "",
        f"Operating τ = {tau:.2f}; pairs total = {len(feats)}; "
        f"gold positive = {n_pos_gold}; predicted positive at τ = {n_pred_pos}; "
        f"FP at τ = {n_actual_fp}; FN at τ = {n_actual_fn}.",
        "",
    ]
    md += _md_table(f"FP50 (label=0, ranked by descending p_oof)", top_fp, records_by_id, top=10)
    md += _md_table(f"FN50 (label=1, ranked by ascending p_oof)", top_fn, records_by_id, top=10)
    (out_dir / "table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(
        f"[failure] {name}: tau={tau:.2f}  total={len(feats)}  gold+={n_pos_gold}  "
        f"FP@tau={n_actual_fp}  FN@tau={n_actual_fn}  -> {out_dir}"
    )
    return summary_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--specs",
        nargs="*",
        default=[
            "wiki:runs/m5_wiki:configs/baseline_wikicontradict.yaml",
            "contradoc_k20:runs/m5_contradoc_k20:configs/baseline_contradoc_k20.yaml",
            "vitaminc:runs/m5_vitaminc:data/vitaminc.jsonl",
            "conflicts:runs/m5_conflicts:configs/baseline_conflicts.yaml",
        ],
        help="Format: name:m5_run_dir:dataset_config_or_jsonl",
    )
    ap.add_argument("--output-dir", default="runs/failure_cases")
    args = ap.parse_args()
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    overall = []
    for spec in args.specs:
        try:
            overall.append(run(spec, out_root))
        except Exception as e:
            print(f"[failure] {spec}: error {e}")
    (out_root / "summary.json").write_text(
        json.dumps(overall, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # Roll-up markdown.
    lines = ["# Failure cases — summary across datasets", ""]
    lines.append("| Dataset | τ | total pairs | gold + | pred + @τ | FP @τ | FN @τ |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for s in overall:
        lines.append(
            f"| {s['name']} | {s['operating_tau']:.2f} | {s['n_pairs_total']} | "
            f"{s['n_gold_positive']} | {s['n_predicted_positive_at_tau']} | "
            f"{s['n_fp_at_tau']} | {s['n_fn_at_tau']} |"
        )
    (out_root / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[failure] wrote summary {out_root}/summary_table.md")


if __name__ == "__main__":
    main()
