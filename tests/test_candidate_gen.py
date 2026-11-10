import numpy as np

from bigdata2026.schemas import Record
from bigdata2026.stages.candidate_gen import (
    gmm_candidates,
    hierarchical_candidates,
    kmeans_candidates,
    topk_candidates,
)


def _toy():
    records = [Record(id=str(i), text=f"sentence {i}") for i in range(20)]
    rng = np.random.default_rng(0)
    # 4 clusters of 5 points each
    centers = rng.normal(size=(4, 8)) * 5
    embeddings = np.vstack(
        [centers[i // 5] + rng.normal(scale=0.1, size=8) for i in range(20)]
    ).astype(np.float32)
    return records, embeddings


def test_topk_returns_pairs():
    records, embeddings = _toy()
    pairs = topk_candidates(records, embeddings, k=3)
    assert pairs
    # No self-pairs, no duplicates
    for a, b in pairs:
        assert a != b
    assert len({frozenset(p) for p in pairs}) == len(pairs)


def test_clustering_methods_run():
    records, embeddings = _toy()
    for fn in (kmeans_candidates, hierarchical_candidates, gmm_candidates):
        pairs = fn(records, embeddings, k_per_cluster=5)
        assert pairs, fn.__name__
