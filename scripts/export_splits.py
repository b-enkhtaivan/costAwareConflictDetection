"""Export split assignments from user-local runs and check local predictions.

Maintainer utility; re-exports split_manifest.json, not model predictions.
Run from the release root with the package on PYTHONPATH.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from bigdata2026.scripts.recompute_nested_m5 import SPECS, _load_run
from bigdata2026.scripts.recompute_endpoint_disjoint_m5 import _fold_map


def main():
    for spec in SPECS:
        summary, rows, X, y, groups, _, pairs, _, group_fn, seed = _load_run(spec)
        endpoint = spec.name.startswith(("wiki", "contradoc"))
        if endpoint:
            all_groups = np.asarray(sorted({group_fn(r[e]) for r in rows for e in ("a", "b")}))
            mapping = _fold_map(all_groups, int(summary["n_folds"]), seed)
            recipe = "KFold(shuffle=True, random_state=seed) on lexicographically sorted natural group IDs"
            filename = "endpoint_disjoint_predictions.jsonl"
        else:
            mapping = {}
            for fold, (_, test) in enumerate(GroupKFold(n_splits=summary["n_folds"]).split(X, y, groups)):
                for group in groups[test]:
                    mapping[str(group)] = fold
            recipe = "GroupKFold(shuffle=False), grouped by Wikipedia page or CONFLICTS instance"
            filename = "nested_oof_predictions.jsonl"
        predictions = [json.loads(line) for line in (Path(spec.run_dir) / filename).read_text().splitlines()]
        for row in predictions:
            actual = sorted({mapping[group_fn(row[e])] for e in ("a", "b")})
            expected = row["outer_key"] if endpoint else [row["outer_fold"]]
            if actual != expected:
                raise ValueError(f"{spec.name}: reconstructed folds disagree with predictions")
        result = {
            "provenance": "Reconstructed from the evaluation recipe; verified against the supplied local predictions.",
            "recipe": recipe, "seed": seed, "n_folds": int(summary["n_folds"]),
            "endpoint_disjoint": endpoint,
            "inner_recipe": ("Four endpoint-disjoint record folds; seed + 1000 + outer_key_index; "
                             "outer keys sorted lexicographically. See recompute_endpoint_disjoint_m5.py."
                             if endpoint else "Four-fold GroupKFold within each outer training partition."),
            "group_to_outer_fold": dict(sorted(mapping.items())),
        }
        (Path(spec.run_dir) / "split_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"{spec.name}: exported and verified {len(mapping)} group assignments")


if __name__ == "__main__":
    main()
