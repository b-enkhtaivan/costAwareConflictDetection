"""Allowlist for the code-only distribution, independent of Git configuration."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORE = {".git", ".venv", "__pycache__", ".pytest_cache", "build", "dist", ".cache"}
LOCAL_ONLY = {"RELEASE_CHECKLIST.ja.md"}
ROOT_FILES = {".gitignore", ".env.example", "LICENSE", "pyproject.toml", "CITATION.cff",
              "references.bib", "environment-observed.json", "SHA256SUMS",
              "README.md", "ARTIFACTS.md", "DATASET_CARD.md", "REPRODUCING.md",
              "THIRD_PARTY_NOTICES.md", "VALIDATION.md"}


def publication_files(root=ROOT):
    allowed, rejected = [], []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if relative.as_posix() in LOCAL_ONLY:
            continue
        if any(part in IGNORE or part.endswith(".egg-info") for part in relative.parts):
            continue
        if path.is_symlink():
            rejected.append(relative.as_posix())
            continue
        if not path.is_file():
            continue
        first = relative.parts[0]
        accept = (
            (len(relative.parts) == 1 and path.name in ROOT_FILES)
            or relative.as_posix() in {"data/manifest.json", "prompts/original_prompts.json"}
            or (first in {"src", "scripts", "tests"} and path.suffix == ".py")
            or (first == "configs" and path.suffix in {".yaml", ".yml"})
            or (first == "licenses" and path.suffix in {".txt", ".md"})
        )
        (allowed if accept else rejected).append(relative.as_posix())
    if rejected:
        raise ValueError("Not part of the code-only distribution (move local data/results outside the publishing copy):\n"
                         + "\n".join(rejected[:30]))
    return [root / relative for relative in allowed]
