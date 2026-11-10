"""Explicit, opt-in acquisition from upstream; nothing downloads at installation.

For WikiContradict/ContraDoc/CONFLICTS supply an HTTPS file URL obtained from the
upstream project. ZIP input is supported by reading only a uniquely named JSON
member. VitaminC/JQaRA use Hugging Face, optionally pinned with --revision.
Users must check the upstream access/license conditions themselves.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.parse import urlparse
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile

SOURCES = {
    "wiki_contradict": ("https://papers.nips.cc/paper_files/paper/2024/hash/c63819755591ea972f8570beffca6b1b-Abstract-Datasets_and_Benchmarks_Track.html", "WikiContradict_dataset_v1.json"),
    "contradoc": ("https://github.com/ddhruvkr/CONTRADOC", "ContraDoc.json"),
    "conflicts": ("https://github.com/google-research-datasets/rag_conflicts", "conflicts.jsonl"),
    "vitaminc": ("tals/vitaminc", "vitaminc.jsonl"),
    "jqara": ("hotchpotch/JQaRA", "jqara.jsonl"),
}


def copy_payload(download: Path, output: Path, member_name: str) -> None:
    if not is_zipfile(download):
        shutil.copyfile(download, output)
        return
    # Do not extract paths from an untrusted archive (including ../ and symlinks).
    with ZipFile(download) as archive:
        matches = [item for item in archive.infolist()
                   if not item.is_dir() and Path(item.filename).name == member_name]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one ZIP member named {member_name}; found {len(matches)}")
        if matches[0].file_size > 512 * 1024 * 1024:
            raise ValueError("ZIP member exceeds the 512 MiB safety limit")
        with archive.open(matches[0]) as source, output.open("wb") as dest:
            shutil.copyfileobj(source, dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=sorted(SOURCES))
    parser.add_argument("--accept-upstream-terms", action="store_true",
                        help="Confirm that you checked and can comply with upstream terms")
    parser.add_argument("--url", help="HTTPS raw-file or ZIP URL selected from the upstream project")
    parser.add_argument("--member-name", help="Exact basename of the data member in a ZIP archive")
    parser.add_argument("--sha256", help="Optional expected hash of the HTTP download (before ZIP unpacking)")
    parser.add_argument("--revision", help="Optional Hugging Face revision/commit")
    parser.add_argument("--split", default="test", help="Hugging Face split")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.accept_upstream_terms:
        parser.error("Read upstream terms, then explicitly pass --accept-upstream-terms; no download performed")
    source, filename = SOURCES[args.dataset]
    out = args.output or Path("data/raw") / filename
    if out.exists():
        parser.error("Output exists; choose another --output path")
    hub = args.dataset in {"vitaminc", "jqara"}
    if hub and (args.url or args.sha256 or args.member_name):
        parser.error("For local/HTTP exports of a Hugging Face dataset, download manually then use prepare_datasets")
    if not hub and (not args.url or urlparse(args.url).scheme != "https"):
        parser.error(f"Obtain the current raw-file/ZIP HTTPS URL from {source} and supply --url")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".download-", dir=out.parent) as work:
        temporary = Path(work) / "source.jsonl"
        if hub:
            from datasets import load_dataset
            dataset = load_dataset(source, split=args.split, revision=args.revision)
            with temporary.open("w", encoding="utf-8") as handle:
                for row in dataset:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            downloaded = Path(work) / "download"
            with urlopen(args.url, timeout=120) as response, downloaded.open("wb") as handle:
                if urlparse(response.geturl()).scheme != "https":
                    raise ValueError("Refusing a redirect to non-HTTPS")
                size = 0
                while block := response.read(1024 * 1024):
                    size += len(block)
                    if size > 512 * 1024 * 1024:
                        raise ValueError("Download exceeds the 512 MiB safety limit")
                    handle.write(block)
            digest = hashlib.sha256(downloaded.read_bytes()).hexdigest()
            if args.sha256 and digest.lower() != args.sha256.lower():
                raise ValueError("Downloaded file hash mismatch")
            copy_payload(downloaded, temporary, args.member_name or filename)
        temporary.replace(out)
    print(f"Obtained {out}; SHA256={hashlib.sha256(out.read_bytes()).hexdigest()}")
    print("Keep downloaded data local. Record the upstream revision and terms for your experiment.")


if __name__ == "__main__":
    main()
