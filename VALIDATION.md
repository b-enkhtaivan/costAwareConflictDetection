# Validation scope for the code-only release

The former data-inclusive release checks are not claims about the current package.
It no longer supplies the datasets, predictions, models, or results needed to
recompute the paper's scores immediately after cloning.

Checks for this revision:

- **42 unit tests passed**, using fabricated examples, covering the original core logic and new
  preparation, archive handling, and publication-boundary checks.
  These include excluding the local maintainer checklist and rejecting unlisted root-level notes.
- Local conversion checks use existing research inputs **outside the release** and
  write only to temporary directories outside it. WikiContradict, ContraDoc, and
  CONFLICTS conversions matched the historical processed-file hashes. VitaminC's
  already-converted file also passed an identity round-trip (the raw Hub schema was
  tested with fabricated rows, not a new download). Those inputs/outputs are not published.
- `scripts/verify_release.py` checks the allowlisted code-only inventory and hashes;
  it rejects local dataset/artifact files instead of silently including them.
- Source compilation and documentation paths are checked without fetching corpora.

No remote downloads, paid generation, or fresh full experiment runs are performed
as part of this packaging revision. Remote acquisition helpers require user review
and explicit invocation; upstream link/schema availability is not verified online.
Dependencies were already available in the local research Python environment;
tests use `PYTHONPATH=src`. A fresh isolated build/install is not claimed.
The original code license is MIT, with copyright (c) 2026 Batnyam Enkhtaivan.
Organizational publication approval and authority to license the code remain
the owner's responsibility; the packaging checks do not establish either.
