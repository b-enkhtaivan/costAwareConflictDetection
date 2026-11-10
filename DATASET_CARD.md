# Data acquisition and local preparation

No dataset is distributed here. Obtain each dataset directly from its provider,
check current access/license conditions, and retain provenance in your local records.
The scripts do not bypass authentication, access restrictions, or provider terms.
`data/manifest.json` is historical reference metadata, not a bundled dataset or a
promise that the latest upstream version has the same hash.

## Sources and expected inputs

| Dataset | Original provider | Local raw input for preparation |
|---|---|---|
| WikiContradict | [NeurIPS paper and supplement](https://papers.nips.cc/paper_files/paper/2024/hash/c63819755591ea972f8570beffca6b1b-Abstract-Datasets_and_Benchmarks_Track.html) | `WikiContradict_dataset_v1.json`, the JSON array from the supplemental archive |
| ContraDoc | [ddhruvkr/CONTRADOC](https://github.com/ddhruvkr/CONTRADOC) | `ContraDoc.json`, a JSON object with `pos` and `neg` document maps |
| CONFLICTS | [google-research-datasets/rag_conflicts](https://github.com/google-research-datasets/rag_conflicts) | JSONL instances with `search_results` and `conflict_type` |
| VitaminC | [tals/vitaminc](https://huggingface.co/datasets/tals/vitaminc) | JSONL export of the `test` split, containing claim/evidence/label/page and original identifiers |
| JQaRA | [hotchpotch/JQaRA](https://huggingface.co/datasets/hotchpotch/JQaRA) | JSONL export containing `passage_row_id`, `text`, and optionally `title` |

Manual acquisition is always supported. Download/extract the relevant source file
yourself, then pass its path through `--source`. Preparation requires no access to
Hugging Face or any model provider.

## Optional acquisition code

Nothing downloads on installation or import. Explicit examples, after reviewing
the source terms:

```bash
python -m bigdata2026.scripts.download_sources \
  --dataset vitaminc --accept-upstream-terms
python -m bigdata2026.scripts.download_sources \
  --dataset jqara --accept-upstream-terms
```

These commands export the upstream `test` splits to `data/raw/vitaminc.jsonl` and
`data/raw/jqara.jsonl`. Install the `download` extra first. To pin a Hub version, pass
`--revision COMMIT_OR_TAG`; otherwise the provider's current default revision is used.

For the three file-based sources, select the current HTTPS raw-file or ZIP download
link on the provider's site and pass it explicitly:

```bash
python -m bigdata2026.scripts.download_sources \
  --dataset contradoc --url 'HTTPS_RAW_FILE_OR_ZIP_URL_FROM_UPSTREAM' \
  --accept-upstream-terms
```

Replace the placeholder; it is not an actual URL. Use `--dataset wiki_contradict`
or `--dataset conflicts` for the other sources. ZIP input selects one member by its
basename, without extracting arbitrary archive paths. Defaults are the filenames in
the table above (`conflicts.jsonl` for CONFLICTS); use `--member-name` if needed.
`--sha256` optionally verifies the downloaded file **before** extraction. Download
paths are configurable with `--output`; an existing file is never silently overwritten.
Provider links/schemas can change; remote downloads were not executed in this offline
environment. If a provider requires a manual login or license agreement, use its
official process and then supply the local file.

## Offline preparation

From the release root, after obtaining the respective inputs:

```bash
python -m bigdata2026.scripts.prepare_datasets --dataset wiki_contradict \
  --source data/raw/WikiContradict_dataset_v1.json
python -m bigdata2026.scripts.prepare_datasets --dataset contradoc \
  --source data/raw/ContraDoc.json
python -m bigdata2026.scripts.prepare_datasets --dataset conflicts \
  --source data/raw/conflicts.jsonl
python -m bigdata2026.scripts.prepare_datasets --dataset vitaminc \
  --source data/raw/vitaminc.jsonl
```

Outputs default to `data/<dataset>.jsonl`, matching the experiment configurations.
Use `--output` for another location. Existing outputs are refused. Add
`--check-reference` only when you intend to reproduce the historical processed bytes;
a mismatch then fails without installing the output. Without that option, a changed
upstream version is allowed and its output hash is printed. Record it with your run.

The historical `fetch_datasets` module is an alias of the offline preparation CLI;
it no longer downloads datasets or assumes bundled source files.

## JQaRA: originals and separately generated perturbations

The historical diagnostic contained 250 original passages plus 245 generated
perturbations (495 records, despite the filename). None of those passages or variants
is supplied. There are two local workflows:

1. Prepare passages with your own previously generated variants:

   ```bash
   python -m bigdata2026.scripts.prepare_datasets --dataset jqara \
     --source data/raw/jqara.jsonl --n-orig 250 --seed 0 \
     --perturbations /path/to/your_variants.jsonl
   ```

   Variant rows use `{"passage_row_id":"your-id","text":"your altered text"}`.
   IDs must belong to the deterministic sample: first deduplicate upstream rows by
   passage ID, shuffle with Python's seed-0 RNG, then take 250. You can omit
   `--perturbations` to prepare **originals only**, but that output has no contradiction
   labels and cannot serve as the synthetic contradiction benchmark.

2. Explicitly generate new variants using your configured API:

   ```bash
   python -m bigdata2026.scripts.build_jqara_500 \
     --source data/raw/jqara.jsonl --allow-api \
     --n-orig 250 --seed 0 --out data/jqara_500.jsonl
   ```

   This separate command sends passages to a model provider and may incur charges.
   It does not download JQaRA itself. Check both dataset and provider conditions.
   New generations and the number of successful variants may differ from the paper;
   a fixed random seed does not make remote generation reproducible.

## Conversion semantics and limits

- WikiContradict extracts standalone A/B passages and symmetric contradiction links.
  The original experimental conversion had 260 records / 130 positive links.
- ContraDoc keeps full documents plus positive evidence strings as separate records:
  historically 1,340 records / 449 positive links. Retrieval can miss those links;
  missed positives still count as false negatives in the primary evaluation.
- VitaminC keeps claim/evidence/page/labels; REFUTES is positive for contradiction
  detection, other labels are negative. The original pool had 55,197 pairs and
  20,265 positives, evaluated with page-grouped CV, not a newly official test split.
- CONFLICTS selects up to 20 passages per instance. All within-instance pairs in a
  conflict-positive instance become **weak positives**, not human-annotated pair
  contradictions. Historically: 458 instances, 4,212 passages, 18,160 candidate pairs,
  7,975 weak positives. The JSONL includes one additional `_gold` header row.
- JQaRA-derived originals and variants retain provenance and `orig_id` links.
  Generated contradictions are deliberately unreliable; lexical artifacts limit
  interpretation of this diagnostic.

Keep local raw files, converted data, features, predictions and failure-case text out
of the public repository. Attribution links and historical license metadata are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); this code does not authorize redistribution.
