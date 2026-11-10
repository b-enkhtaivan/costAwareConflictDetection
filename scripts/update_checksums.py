"""Maintainer utility: regenerate SHA256SUMS after intentional release edits."""
import hashlib
from pathlib import Path
from publication_policy import ROOT, publication_files

def main():
    lines = []
    for path in publication_files():
        relative = path.relative_to(ROOT)
        if path.name == "SHA256SUMS":
            continue
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {relative.as_posix()}")
    (ROOT / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(f"Wrote hashes for {len(lines)} release files")


if __name__ == "__main__":
    main()
