# Locally generated artifact map

**No experiment artifacts are included.** The paths below describe files produced
by your own runs, or previously obtained lawful local research outputs. They are
excluded from this code-only distribution and from Git by `.gitignore`.

| Local artifact | Meaning |
|---|---|
| `data/*.jsonl`, `data/raw/` | User-obtained source data and converted experimental inputs |
| `runs/m5_*/features.jsonl` | Candidate IDs, labels, NLI/text features and, in some cases, passage text |
| `runs/m5_*/endpoint_disjoint_predictions.jsonl` | Primary WikiContradict/ContraDoc held-out predictions excluding both endpoint groups from training |
| `runs/m5_*/nested_oof_predictions.jsonl` | Primary VitaminC/CONFLICTS pair predictions with inner-fold threshold selection |
| `runs/m5_conflicts/nested_instance_oof_predictions.jsonl` | Separately optimized instance-level threshold decisions |
| `runs/m5_*/lgbm.txt` | Full-data fitted models, not outer-fold held-out models |
| `runs/*/judge*.jsonl`, `runs/downstream_qa_*/` | LLM decisions, generated responses and downstream evaluation outputs |
| `runs/failure_cases/` | Retrieved corpus text and exploratory error examples |
| `reproduced/`, `paper_figures/` | Locally generated plots and reports |

Do not publish these paths as part of this repository, even if an artifact appears
to contain only numerical features. This conservative boundary avoids distributing
per-example derived information along with the code.

The final primary protocols are implemented in `recompute_endpoint_disjoint_m5`
and `recompute_nested_m5`. For WikiContradict/ContraDoc, the one-endpoint grouped
`p_oof` values written by the historical trainers are **legacy diagnostics**; both
endpoints must be excluded for the primary evaluation. Pooled best-threshold sweep
maxima are not independently held-out test scores.

Historical code names M3/M5/M6 mean NLI features / learned filter / top-B analysis.
`openai4.1-mini` and `openai4.1` are historical aliases mapped by the public adapter
to GPT-4.1 mini and GPT-4.1. These aliases do not identify a frozen remote-model snapshot.

`scripts/export_splits.py` reconstructs group assignments from your local run inputs
and checks them against local predictions. It does not supply the original split files.
`scripts/reproduce_cached.py` requires locally generated experiment results and refuses
to run when essential caches are absent. It is not an out-of-the-box reproduction of
the paper's figures in the data-free release.
