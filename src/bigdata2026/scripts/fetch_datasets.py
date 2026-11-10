"""Prepare locally obtained datasets, without downloads or API calls.

Historical module alias; prefer ``bigdata2026.scripts.prepare_datasets``.
No dataset is bundled. See DATASET_CARD.md for acquisition and input schemas.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
import tempfile

from .convert_conflicts_to_pairs import convert


def convert_wiki(src: Path, out: Path) -> None:
    data = json.loads(src.read_text(encoding="utf-8"))
    with out.open("w", encoding="utf-8") as f:
        for i, row in enumerate(data):
            ann = row.get("annotationResult") or {}
            texts = [ann.get(f"paragraph{s}_information_standalone")
                     or ann.get(f"paragraph{s}_information")
                     or row.get(f"paragraph_{s}_clean") or row.get(f"paragraph_{s}")
                     for s in ("A", "B")]
            if not all(texts):
                continue
            for side, other, text in zip(("A", "B"), ("B", "A"), texts):
                record = {"id": f"wc:{i}:{side}", "text": text,
                          "contradicts": [f"wc:{i}:{other}"],
                          "meta": {"question_id": f"wc:{i}", "title": row.get("title"),
                                   "side": side, "article": ann.get(f"paragraph{side}_article")}}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


def convert_contradoc(src: Path, out: Path) -> None:
    data = json.loads(src.read_text(encoding="utf-8"))
    with out.open("w", encoding="utf-8") as f:
        for label in ("pos", "neg"):
            for uid, entry in (data.get(label) or {}).items():
                tid, eid = f"cd:{label}:{uid}:doc", f"cd:{label}:{uid}:ev"
                meta = {key: entry.get(key) for key in
                        ("doc_type", "contra_plug", "contra_type", "scope")}
                meta["label"] = label
                f.write(json.dumps({"id": tid, "text": entry.get("text", ""),
                                    "contradicts": [eid] if label == "pos" else [],
                                    "meta": {**meta, "kind": "document"}}, ensure_ascii=False) + "\n")
                if label == "pos":
                    f.write(json.dumps({"id": eid, "text": entry.get("evidence", ""),
                                        "contradicts": [tid],
                                        "meta": {**meta, "kind": "evidence"}}, ensure_ascii=False) + "\n")


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def convert_vitaminc(src: Path, out: Path) -> None:
    with out.open("w", encoding="utf-8") as handle:
        for i, row in enumerate(read_jsonl(src)):
            record = {"id": str(row.get("unique_id") or row.get("id") or f"v:{i}"),
                      "claim": row["claim"], "evidence": row.get("evidence") or "",
                      "label": row.get("label", "NOT ENOUGH INFO"), "page": row.get("page")}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def sample_jqara(src: Path, n_orig: int = 250, seed: int = 0) -> list[dict]:
    if n_orig < 1:
        raise ValueError("n_orig must be positive")
    seen = {}
    for row in read_jsonl(src):
        pid = str(row["passage_row_id"])
        if pid not in seen:
            seen[pid] = {"passage_row_id": pid, "text": row["text"], "title": row.get("title")}
    pool = list(seen.values())
    random.Random(seed).shuffle(pool)
    return pool[:n_orig]


def prepare_jqara(src: Path, out: Path, *, perturbations: Path | None = None,
                  n_orig: int = 250, seed: int = 0, split: str = "test") -> None:
    originals = sample_jqara(src, n_orig, seed)
    variants = {}
    for row in read_jsonl(perturbations) if perturbations is not None else []:
        pid = str(row["passage_row_id"])
        if pid in variants or not isinstance(row["text"], str) or not row["text"].strip():
            raise ValueError("Duplicate passage ID or empty perturbation")
        variants[pid] = row["text"]
    selected = {row["passage_row_id"] for row in originals}
    if set(variants) - selected:
        raise ValueError("Perturbation IDs must belong to the selected original passages")
    with out.open("w", encoding="utf-8") as handle:
        for row in originals:
            pid = row["passage_row_id"]
            meta = {"source": "jqara", "split": split, "title": row["title"], "passage_row_id": pid}
            handle.write(json.dumps({"id": f"o:{pid}", "text": row["text"],
                                      "meta": {**meta, "kind": "original"}}, ensure_ascii=False) + "\n")
        for row in originals:
            pid = row["passage_row_id"]
            if pid in variants:
                meta = {"source": "jqara", "split": split, "title": row["title"],
                        "passage_row_id": pid, "kind": "perturbed", "generator": "user-supplied"}
                handle.write(json.dumps({"id": f"p:{pid}", "text": variants[pid],
                                          "orig_id": f"o:{pid}", "meta": meta}, ensure_ascii=False) + "\n")
    if not variants:
        print("JQaRA originals only: no contradiction labels; supply perturbations for that experiment.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True,
                        choices=["wiki_contradict", "contradoc", "conflicts", "vitaminc", "jqara"])
    parser.add_argument("--source", required=True, type=Path, help="Locally obtained raw JSON/JSONL file")
    parser.add_argument("--output", type=Path, help="Defaults to data/<dataset>.jsonl")
    parser.add_argument("--perturbations", type=Path, help="JQaRA only: user-created variant JSONL")
    parser.add_argument("--n-orig", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", default="test")
    parser.add_argument("--check-reference", action="store_true", help="Require the historical processed-file hash")
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    args = parser.parse_args()
    name = "jqara_500" if args.dataset == "jqara" else args.dataset
    out = args.output or Path("data") / f"{name}.jsonl"
    if not args.source.is_file():
        parser.error("Source file is missing; obtain it using DATASET_CARD.md first")
    if out.exists():
        parser.error("Output already exists; choose a new --output path")
    if args.perturbations is not None and args.dataset != "jqara":
        parser.error("--perturbations is only supported for JQaRA")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=out.parent) as work:
        temporary = Path(work) / out.name
        if args.dataset == "jqara":
            prepare_jqara(args.source, temporary, perturbations=args.perturbations,
                          n_orig=args.n_orig, seed=args.seed, split=args.split)
        else:
            converters = {"wiki_contradict": convert_wiki, "contradoc": convert_contradoc,
                          "conflicts": convert, "vitaminc": convert_vitaminc}
            converters[args.dataset](args.source, temporary)
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        if args.check_reference:
            manifest = json.loads(args.manifest.read_text())
            if digest != manifest[name]["sha256"]:
                raise SystemExit("Processed hash differs from historical reference; output not installed. "
                                 "Upstream revisions or newly generated variants may differ.")
        temporary.replace(out)
    print(f"Prepared {out}; SHA256={digest}. Keep this dataset local (not for this code release).")


if __name__ == "__main__":
    main()
