# Run the code with your own local inputs

The public package contains code only. You must first obtain the upstream datasets
and prepare them as described in [DATASET_CARD.md](DATASET_CARD.md). All commands run
from the release root; all data and generated artifacts remain local and Git-ignored.

## Environment and tests

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,download]'
python -m pytest -q
```

Python 3.10+ is required. Package installation needs the dependencies and build tools
(`setuptools>=68`, `wheel`) available locally or through an approved package source.
For an existing environment with runtime dependencies installed, prefix commands with
`PYTHONPATH=src` instead. Tests use fabricated examples, not downloaded corpora.
`environment-observed.json` records packaging-time versions, not a historical lockfile.

## Example: WikiContradict from an independently obtained source

```bash
python -m bigdata2026.scripts.prepare_datasets --dataset wiki_contradict \
  --source /path/to/WikiContradict_dataset_v1.json

python -m bigdata2026.scripts.extract_nli_features \
  --config configs/baseline_wikicontradict.yaml \
  --output runs/m5_nli_features_wiki/nli_features.jsonl
```

Feature extraction uses local embedding/NLI inference and may download model weights
unless they are cached. It can be expensive without a GPU. Inspect `--help` for
model, batch-size and length settings; use the same choices as the experiment being
replicated. Weights are not distributed here.

The historical WikiContradict/ContraDoc trainers also expect per-pair LLM baseline
cache files. Generate them explicitly, only after agreeing to provider data handling
and cost, using the configured baseline runner:

```bash
python -m bigdata2026.runner --config configs/baseline_wikicontradict.yaml
python -m bigdata2026.scripts.train_m5_wiki --num-boost-round 300
OMP_NUM_THREADS=2 python -m bigdata2026.scripts.recompute_endpoint_disjoint_m5 \
  --datasets wiki --num-boost-round 300
```

**The runner command above invokes the configured LLM and may incur charges.**
It sends passages to that provider. Set credentials only through environment variables;
never commit them. `.env.example` is a template, not automatically loaded. The default
public transport uses `OPENAI_API_KEY` and optionally `OPENAI_BASE_URL`.

For the primary result, use the final endpoint-disjoint prediction/summary, not the
intermediate trainer's one-endpoint grouped sweep. Old caches can cause calls to be
reused; use separate working copies or output directories for new experiments.

## Other datasets

- **ContraDoc:** prepare its JSON, extract features with `configs/baseline_contradoc.yaml`
  to `runs/m5_nli_features_contradoc/nli_features.jsonl`, run the baseline if comparing
  to an LLM, then `train_m5_contradoc`, followed by
  `recompute_endpoint_disjoint_m5 --datasets contradoc --num-boost-round 300`.
  Wiki top-10 and ContraDoc top-20 have separate configurations, feature caches and
  output directories; inspect the training scripts' `--help` to set them consistently.
- **VitaminC:** prepare its JSONL; use `extract_nli_features_vitaminc`, then
  `train_m5_vitaminc`, then `recompute_nested_m5 --datasets vitaminc --num-boost-round 300`.
  This learned-filter path needs no LLM baseline, but does require local model inference.
- **CONFLICTS:** prepare its JSONL; extract with `configs/baseline_conflicts.yaml` to
  `runs/m5_nli_features_conflicts/nli_features.jsonl`; use `train_m5_conflicts`, then
  `recompute_nested_m5 --datasets conflicts --num-boost-round 300`. Its pair labels are
  weak labels derived from instances. Without a judge cache, do not interpret the
  trainer's LLM-comparison fields as measured LLM performance.
- **JQaRA:** prepare your own originals and perturbations as documented in the data
  guide. The historical generated derivative is not supplied and cannot be recovered
  from the reference hash. New generations may have different size and scores.

The ordinary nested-threshold script reuses outer OOF probabilities produced by the
preceding trainer and refits inner models for threshold selection. The endpoint-disjoint
script refits both levels. Do not use the ordinary protocol for pooled top-k candidates
connecting two source groups.

## Analysis and exact-reproduction limits

Plotting/aggregation, budget, ablation, scaling, failure analysis, and downstream QA
scripts remain under `src/bigdata2026/scripts/`. They expect their corresponding inputs
from prior local runs; the feature-training steps alone do not create every cache.
`scripts/reproduce_cached.py` runs the multi-figure analysis only after all required
experiments have been performed. Downstream generation/judging requires additional
model calls, not just processed data.

The original pair-judge template is Japanese even for English data; changing it is a
new experiment. Literal prompts are in `prompts/original_prompts.json`.
Historical aliases mapped to currently available models need not reproduce previous
answers. Upstream version drift, remote-model changes, generated variants, and numerical
library differences also limit exact reproduction. This code-only release does **not**
promise recovery of the original predictions or reported numbers without the original
inputs and model conditions. The reference hashes can test equality, not reconstruct data.

## Publication checks versus local experiment checks

`python scripts/verify_release.py` verifies that a **clean publication copy** contains
only approved source/configuration/documentation files with matching hashes. It fails
if downloaded data or experiment outputs are present, even when Git ignores them.
Use a clean code-only copy for publication; do not remove your research data just to
satisfy this check. `scripts/update_checksums.py` is a maintainer utility for intentional
code/doc changes, not a tool to add datasets to the release inventory.
