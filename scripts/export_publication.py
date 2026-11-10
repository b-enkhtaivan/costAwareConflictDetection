"""Export only the audited publication inventory into a new, clean directory.

Usage: python scripts/export_publication.py --output /path/to/new/public-copy
No Git history, local checklist, credentials, datasets, or caches are copied.
Run verify_release.py before exporting; this command does not replace a secret scan.
"""
import argparse
from pathlib import Path
import shutil

from publication_policy import ROOT, publication_files
from verify_release import main as verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    destination = args.output.resolve()
    if destination == ROOT or ROOT in destination.parents:
        parser.error("The public copy must be outside the source release directory")
    if destination.exists():
        parser.error("Output already exists; choose a new directory (no overwrites)")
    verify()
    files = publication_files()
    destination.mkdir(parents=True, exist_ok=False)
    for source in files:
        target = destination / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    print(f"Exported {len(files)} public files. No Git history was copied.")


if __name__ == "__main__":
    main()
