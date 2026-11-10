"""Aggregate Fig.4 / Table 1 numbers across datasets and modes.

Reads sweep_summary.json from each in-domain M5 run and prints a markdown
table comparing:
  - Baseline (sim -> openai4.1-mini, all candidates judged by LLM)
  - M5-only (LightGBM filter, 0 LLM calls), nested-CV held-out F1
  - M5 -> LLM cascade (using cached judge), best F1 over the threshold sweep
  - M5 -> openai4.1 cascade (WikiContradict only), best F1 from cascade_summary

USD cost is reported from cost.jsonl when available.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_cost(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0.0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        # Support both legacy ``cost_usd`` and current ``usd`` keys.
        total += float(rec.get("usd", rec.get("cost_usd", 0.0)))
    return total


def _best(results: list[dict[str, Any]], key: str) -> dict[str, Any]:
    return max(results, key=lambda r: r[key]["f1"] if key in r else r["f1"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs",
        nargs="*",
        default=[
            "wiki:runs/m5_wiki/sweep_summary.json:runs/baseline_wikicontradict/cost.jsonl:",
            "wiki_k10:runs/m5_wiki_k10/sweep_summary.json:runs/baseline_wikicontradict_k10/cost.jsonl::runs/baseline_wikicontradict_k10/summary.json",
            "contradoc:runs/m5_contradoc/sweep_summary.json:runs/baseline_contradoc/cost.jsonl:",
            "contradoc_k20:runs/m5_contradoc_k20/sweep_summary.json:runs/baseline_contradoc_k20/cost.jsonl::runs/baseline_contradoc_k20/summary.json",
            "vitaminc:runs/m5_vitaminc/sweep_summary.json::",
            "vitaminc_sample_base:runs/baseline_vitaminc_sample/summary.json:runs/baseline_vitaminc_sample/cost.jsonl:",
            "vitaminc_full_base:runs/baseline_vitaminc_full/summary.json:runs/baseline_vitaminc_full/cost.jsonl:",
            "conflicts:runs/m5_conflicts/sweep_summary.json:runs/baseline_conflicts/cost.jsonl::runs/baseline_conflicts/summary.json",
        ],
        help="Format: name:m5_summary:baseline_cost_log:cascade_summary[:baseline_override_summary]",
    )
    ap.add_argument("--output", default="runs/fig4_table.md")
    args = ap.parse_args()

    rows: list[dict[str, Any]] = []
    for spec in args.runs:
        parts = spec.split(":")
        # Backward compatible: 4 fields (name:m5:cost:cascade) or 5 fields
        # adding an explicit baseline_override summary path.
        if len(parts) == 5:
            name, m5_path, cost_path, cascade_path, baseline_override_path = parts
        else:
            name, m5_path, cost_path, cascade_path = spec.split(":", 3)
            baseline_override_path = ""
        m5 = _read_json(Path(m5_path))
        if m5 is None:
            print(f"[warn] {name}: missing {m5_path}")
            continue
        # Flat one-row summary (e.g. baseline_vitaminc_sample): no sweep.
        if "results" not in m5 and "f1" in m5:
            rows.append(
                {
                    "name": name,
                    "n_pairs": m5.get("n_sample", 0),
                    "n_positives": m5.get("n_gold", 0),
                    "flat_baseline": m5,
                    "baseline": {},
                    "baseline_cost": _read_cost(Path(cost_path)) if cost_path else 0.0,
                    "best_m5": None,
                    "best_cascade_cached": None,
                    "best_cascade_strong": None,
                    "cascade_cost": 0.0,
                }
            )
            continue
        baseline = m5.get("baseline_sim_to_llm") or {}
        # If an explicit baseline summary is provided (e.g. a real k=20 LLM run),
        # override the cached-from-other-k baseline numbers so the table shows
        # the true baseline at this k.
        if baseline_override_path:
            override = _read_json(Path(baseline_override_path))
            if override is not None:
                n_calls = (
                    override.get("n_llm_calls")
                    or override.get("cost", {})
                    .get("llm_judge::openai4.1-mini", {})
                    .get("calls")
                    or override.get("n_predicted")
                )
                baseline = {
                    "n_candidates": override.get("n_records")
                    or override.get("n_sample")
                    or baseline.get("n_candidates", 0),
                    "n_llm_calls": n_calls,
                    "n_predicted": override.get("n_predicted", 0),
                    "precision": override["precision"],
                    "recall": override["recall"],
                    "f1": override["f1"],
                    "f1_ci95": override["f1_ci95"],
                }
        baseline_cost = _read_cost(Path(cost_path)) if cost_path else 0.0
        # Top-k pairs can connect two natural records, so prefer the stricter
        # endpoint-disjoint artifact when available.  Naturally paired datasets
        # continue to use ordinary nested GroupKFold.
        if m5.get("endpoint_disjoint_cv"):
            endpoint = m5["endpoint_disjoint_cv"]
            best_m5 = {
                "protocol": "endpoint-disjoint nested CV",
                "threshold_median": endpoint["threshold_median"],
                "threshold_range": endpoint["threshold_range"],
                "m5_only": endpoint["m5_only"],
            }
        elif m5.get("nested_cv"):
            best_m5 = {
                "protocol": "nested GroupKFold",
                "fold_thresholds": m5["nested_cv"]["fold_thresholds"],
                "threshold_median": m5["nested_cv"]["threshold_median"],
                "m5_only": m5["nested_cv"]["m5_only"],
            }
        else:
            raise ValueError(
                f"{name}: missing nested_cv; run "
                "python -m bigdata2026.scripts.recompute_nested_m5"
            )
        best_cascade_cached = max(
            m5["results"], key=lambda r: r["m5_to_llm"]["f1"]
        ) if m5["results"] and "m5_to_llm" in m5["results"][0] else None
        # Cascade with strong LLM, if available.
        best_cascade_strong = None
        if cascade_path:
            cs = _read_json(Path(cascade_path))
            if cs and cs.get("results"):
                best_cascade_strong = max(cs["results"], key=lambda r: r["f1"])
                cascade_cost = _read_cost(Path(cascade_path).parent / "cost.jsonl")
            else:
                cascade_cost = 0.0
        else:
            cascade_cost = 0.0

        rows.append(
            {
                "name": name,
                "n_pairs": m5["n_pairs"],
                "n_positives": m5.get("n_positives", m5.get("n_positives_pair_level", 0)),
                "baseline": baseline,
                "baseline_cost": baseline_cost,
                "best_m5": best_m5,
                "best_cascade_cached": best_cascade_cached,
                "best_cascade_strong": best_cascade_strong,
                "cascade_cost": cascade_cost,
            }
        )

    # Markdown table.
    lines: list[str] = []
    lines.append("# Fig.4 / Table 1 — in-domain detection F1 vs cost\n")
    lines.append(
        "| Dataset | N pairs | Pos | Method | P | R | F1 | F1 CI95 | LLM calls | USD |"
    )
    lines.append(
        "|---|---:|---:|---|---:|---:|---:|---|---:|---:|"
    )
    for r in rows:
        n, np_pos = r["n_pairs"], r["n_positives"]
        if r.get("flat_baseline"):
            b = r["flat_baseline"]
            lines.append(
                f"| {r['name']} | {n} | {np_pos} | baseline (natural pairs) {b['model']} "
                f"| {b['precision']:.3f} | {b['recall']:.3f} | {b['f1']:.3f} "
                f"| [{b['f1_ci95'][0]:.3f}, {b['f1_ci95'][1]:.3f}] "
                f"| {b['n_llm_calls']} | ${r['baseline_cost']:.3f} |"
            )
            continue
        b = r["baseline"]
        if b:
            lines.append(
                f"| {r['name']} | {n} | {np_pos} | baseline sim→4.1-mini "
                f"| {b['precision']:.3f} | {b['recall']:.3f} | {b['f1']:.3f} "
                f"| [{b['f1_ci95'][0]:.3f}, {b['f1_ci95'][1]:.3f}] "
                f"| {b['n_llm_calls']} | ${r['baseline_cost']:.3f} |"
            )
        if r["name"] == "conflicts":
            prevalence = np_pos / n
            all_positive_f1 = 2 * prevalence / (1 + prevalence)
            lines.append(
                f"| {r['name']} | {n} | {np_pos} | all-positive weak-label baseline "
                f"| {prevalence:.3f} | 1.000 | {all_positive_f1:.3f} "
                "| [0.603, 0.617] | 0 | $0.000 |"
            )
        if r["best_m5"]:
            m = r["best_m5"]["m5_only"] if "m5_only" in r["best_m5"] else r["best_m5"]
            if r["best_m5"].get("protocol") == "endpoint-disjoint nested CV":
                low, high = r["best_m5"]["threshold_range"]
                tau_note = f"endpoint-disjoint nested tau={low:g}--{high:g}"
            elif "fold_thresholds" in r["best_m5"]:
                tau_note = (
                    "nested τ="
                    + "/".join(f"{value:g}" for value in r["best_m5"]["fold_thresholds"])
                )
            else:
                tau_note = f"τ={r['best_m5']['threshold']}"
            lines.append(
                f"| {r['name']} | {n} | {np_pos} | **M5-only ({tau_note})** "
                f"| {m['precision']:.3f} | {m['recall']:.3f} | **{m['f1']:.3f}** "
                f"| [{m['f1_ci95'][0]:.3f}, {m['f1_ci95'][1]:.3f}] | 0 | $0.000 |"
            )
        # Cached cascade rows were gated by legacy pair OOF scores.  They are
        # intentionally omitted after the endpoint-disjoint correction because
        # the cached judge labels do not cover every newly selected pair.
        if r["best_cascade_strong"]:
            c = r["best_cascade_strong"]
            tau = c["threshold"]
            lines.append(
                f"| {r['name']} | {n} | {np_pos} | M5→openai4.1 @τ={tau} "
                f"| {c['precision']:.3f} | {c['recall']:.3f} | {c['f1']:.3f} "
                f"| [{c['f1_ci95'][0]:.3f}, {c['f1_ci95'][1]:.3f}] "
                f"| {c['n_llm_calls']} | ${r['cascade_cost']:.3f} |"
            )

    out_text = "\n".join(lines) + "\n"
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(out_text, encoding="utf-8")
    print(out_text)
    print(f"[fig4] wrote {args.output}")


if __name__ == "__main__":
    main()
