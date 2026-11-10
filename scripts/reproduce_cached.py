"""Regenerate figures/tables from artifacts created locally by the user.

No input datasets or run artifacts are supplied in this code-only release.
Run from the release root after running the experiments. No model/API calls.
Historical plotting modules may also write runs/fig2_table.md, a derived table.
"""
from pathlib import Path
import subprocess
import sys


def main():
    if not Path("data/manifest.json").is_file():
        raise SystemExit("Run this command from the release root")
    required = ["runs/m5_wiki/sweep_summary.json", "runs/m5_wiki_k10/sweep_summary.json",
                "runs/m5_contradoc/sweep_summary.json", "runs/m5_contradoc_k20/sweep_summary.json",
                "runs/m5_vitaminc/sweep_summary.json", "runs/m5_conflicts/sweep_summary.json",
                "runs/fig5_scaling/scaling.json", "runs/downstream_qa_wiki/judged.jsonl",
                "runs/downstream_qa_wiki_qwen32b/judged.jsonl", "runs/downstream_qa_conflicts/judged.jsonl"]
    missing = [name for name in required if not Path(name).is_file()]
    if missing:
        raise SystemExit("No bundled result caches. Run the experiments in REPRODUCING.md first. "
                         "Missing inputs include:\n" + "\n".join(missing))
    Path("reproduced/figures").mkdir(parents=True, exist_ok=True)
    commands = [
        ("plot_fig4", "--output-dir", "reproduced/figures"),
        ("plot_fig1", "--output-dir", "reproduced/figures"),
        ("plot_fig2", "--output", "reproduced/figures/fig2_nli_model"),
        ("plot_fig5", "--output-dir", "reproduced/figures"),
        ("fig6_type_stratified", "--out-dir", "reproduced/type_slices", "--fig-dir", "reproduced/figures"),
        ("m6_budget", "--output-dir", "reproduced/budget", "--fig-dir", "reproduced/figures"),
        ("aggregate_fig7", "--summary", "reproduced/wiki_qa.json", "--table", "reproduced/wiki_qa.md"),
        ("aggregate_fig7", "--judged", "runs/downstream_qa_wiki_qwen32b/judged.jsonl",
         "--summary", "reproduced/qwen_qa.json", "--table", "reproduced/qwen_qa.md"),
        ("aggregate_fig7_conflicts", "--summary", "reproduced/conflicts_qa.json", "--table", "reproduced/conflicts_qa.md"),
    ]
    for module, *args in commands:
        subprocess.run([sys.executable, "-m", f"bigdata2026.scripts.{module}", *args], check=True)
    print("Cached analyses complete: reproduced/")


if __name__ == "__main__":
    main()
