# Cost-Aware Contradiction Detection for RAG Candidate Pairs

Code and data-preparation recipes for the paper by **Batnyam Enkhtaivan,
NEC Corporation**, accepted as a regular paper at IEEE Big Data 2026.

**Code-only distribution.** No raw/processed datasets, synthetic passages,
per-example features, labels, predictions, split assignments, trained models,
failure-case dumps, or experiment caches are included. Users obtain data from
the original providers under the applicable terms and prepare it locally.

The original code and accompanying documentation are licensed under the
[MIT License](LICENSE). Copyright (c) 2026 Batnyam Enkhtaivan.
Third-party materials retain their respective terms; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Data acquisition code does not
grant permission to use or redistribute an upstream dataset. Organizational
publication approval is a separate step.

Repository: https://github.com/b-enkhtaivan/costAwareConflictDetection

## Start here

```bash
python scripts/verify_release.py
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,download]'
python -m pytest -q
```

The first command uses only Python's standard library. It verifies this code-only
package and file hashes, **not** the paper's experimental scores.

Then follow [DATASET_CARD.md](DATASET_CARD.md):

1. Check upstream terms and obtain the source files manually or through the opt-in
   `download_sources` command.
2. Run `prepare_datasets` on those local files. This conversion step uses no network
   and no paid API.
3. Follow [REPRODUCING.md](REPRODUCING.md) to extract features and run experiments.

Example after independently obtaining the raw ContraDoc file:

```bash
python -m bigdata2026.scripts.prepare_datasets \
  --dataset contradoc --source /path/to/ContraDoc.json
```

This creates local `data/contradoc.jsonl`. All local datasets and `runs/` outputs
are excluded by `.gitignore`; do not force-add them or upload the working folder
after it has been populated with data.

## Contents

- `src/bigdata2026/`: acquisition/conversion, loaders, retrieval, NLI features,
  LightGBM, cross-validation, evaluation, plots, and downstream QA code.
- `configs/`, `prompts/`: configurations and prompt templates; no dataset examples.
- `data/manifest.json`: upstream URLs, historical processed-file hashes/counts, and
  historical license metadata only. No dataset bytes or record-level IDs.
- `scripts/`, `tests/`: publication checks, local analysis helpers, and tests using
  small fabricated examples.
- `licenses/`, [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md): attribution and reference
  notices. Inclusion of a license text does not imply that its dataset is bundled.

## Reproducibility boundary

This release supplies the method and preparation code, not the historical results
cache. New downloads, model versions, and LLM generations can differ from the original
experiments. In particular, regenerating the JQaRA perturbations will not guarantee
the same 495-record derivative. See [ARTIFACTS.md](ARTIFACTS.md) for locally generated
file meanings and the distinction between primary and legacy evaluations.

## Citation

```bibtex
@inproceedings{enkhtaivan2026costaware,
  author = {Batnyam Enkhtaivan},
  title = {Cost-Aware Contradiction Detection for RAG Candidate Pairs},
  booktitle = {IEEE International Conference on Big Data},
  year = {2026}
}
```

Add the proceedings identifiers when assigned. Also cite the
original datasets you use. [VALIDATION.md](VALIDATION.md) states what was tested locally.
