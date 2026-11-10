"""Verify code-only packaging and integrity, not experimental scores.

No dependencies, downloads, model loading, or data access outside this folder.
Fails if local data/results or unrecognized files are present in the release copy.
"""
import hashlib
from pathlib import Path

from publication_policy import ROOT, publication_files


def main():
    actual = {p.relative_to(ROOT).as_posix() for p in publication_files() if p.name != "SHA256SUMS"}
    checksums = ROOT / "SHA256SUMS"
    expected = {}
    for line in checksums.read_text().splitlines():
        digest, relative = line.split("  ", 1)
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or relative in expected:
            raise ValueError("Invalid checksum path or duplicate entry")
        expected[relative] = digest
    if actual != set(expected):
        raise ValueError(f"Inventory differs: added={sorted(actual - set(expected))}, missing={sorted(set(expected) - actual)}")
    for relative, digest in expected.items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Hash mismatch: {relative}")
    print(f"PASS: {len(expected)} code/documentation/configuration files; no distributed datasets or run artifacts.")
    print("This checks packaging, not paper metrics. Obtain and prepare data separately to run experiments.")


if __name__ == "__main__":
    main()
