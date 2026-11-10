"""Candidate-pair generation: Top-k neighbors, K-means, hierarchical, GMM.

Mirrors the 国内大会 paper baselines so we can reproduce Table 1.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture

from ..schemas import Record


def _norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n = np.where(n == 0, 1.0, n)
    return x / n


def topk_candidates(
    records: list[Record],
    embeddings: np.ndarray,
    k: int = 5,
) -> list[tuple[str, str]]:
    emb = _norm(embeddings.astype(np.float32))
    sims = emb @ emb.T
    np.fill_diagonal(sims, -np.inf)
    idx = np.argpartition(-sims, kth=k, axis=1)[:, :k]
    pairs: set[frozenset[str]] = set()
    for i, neighbors in enumerate(idx):
        for j in neighbors:
            pairs.add(frozenset({records[i].id, records[int(j)].id}))
    return sorted(tuple(sorted(p)) for p in pairs)


def _cluster_pairs(records: list[Record], labels: np.ndarray) -> list[tuple[str, str]]:
    groups: dict[int, list[str]] = {}
    for r, lbl in zip(records, labels.tolist()):
        groups.setdefault(int(lbl), []).append(r.id)
    pairs: set[frozenset[str]] = set()
    for ids in groups.values():
        if len(ids) < 2:
            continue
        for a, b in combinations(ids, 2):
            pairs.add(frozenset({a, b}))
    return sorted(tuple(sorted(p)) for p in pairs)


def kmeans_candidates(
    records: list[Record],
    embeddings: np.ndarray,
    k_per_cluster: int = 5,
    seed: int = 0,
) -> list[tuple[str, str]]:
    n_clusters = max(2, len(records) // k_per_cluster)
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init="auto")
    labels = km.fit_predict(embeddings)
    return _cluster_pairs(records, labels)


def hierarchical_candidates(
    records: list[Record],
    embeddings: np.ndarray,
    k_per_cluster: int = 5,
) -> list[tuple[str, str]]:
    n_clusters = max(2, len(records) // k_per_cluster)
    hc = AgglomerativeClustering(n_clusters=n_clusters)
    labels = hc.fit_predict(embeddings)
    return _cluster_pairs(records, labels)


def gmm_candidates(
    records: list[Record],
    embeddings: np.ndarray,
    k_per_cluster: int = 5,
    seed: int = 0,
) -> list[tuple[str, str]]:
    n_clusters = max(2, len(records) // k_per_cluster)
    gm = GaussianMixture(n_components=n_clusters, random_state=seed, covariance_type="diag")
    gm.fit(embeddings)
    labels = gm.predict(embeddings)
    return _cluster_pairs(records, labels)


def within_group_candidates(
    records: list[Record],
    embeddings: np.ndarray,  # noqa: ARG001 (kept for signature parity)
    group_key: str = "instance_id",
) -> list[tuple[str, str]]:
    """Enumerate all pairs of records that share ``meta[group_key]``.

    Used for instance-level corpora such as CONFLICTS, where each "instance"
    is a query with a small set of retrieved passages and the candidate
    space is fully enumerated within each instance.
    """
    groups: dict[str, list[str]] = {}
    for r in records:
        key = r.meta.get(group_key)
        if key is None:
            continue
        groups.setdefault(str(key), []).append(r.id)
    pairs: set[frozenset[str]] = set()
    for ids in groups.values():
        if len(ids) < 2:
            continue
        for a, b in combinations(ids, 2):
            pairs.add(frozenset({a, b}))
    return sorted(tuple(sorted(p)) for p in pairs)


def generate(
    method: str,
    records: list[Record],
    embeddings: np.ndarray,
    **kwargs,
) -> list[tuple[str, str]]:
    method = method.lower()
    if method == "topk":
        return topk_candidates(records, embeddings, k=kwargs.get("k", 5))
    if method == "kmeans":
        return kmeans_candidates(records, embeddings, k_per_cluster=kwargs.get("k_per_cluster", 5), seed=kwargs.get("seed", 0))
    if method in {"hierarchical", "agglomerative"}:
        return hierarchical_candidates(records, embeddings, k_per_cluster=kwargs.get("k_per_cluster", 5))
    if method == "gmm":
        return gmm_candidates(records, embeddings, k_per_cluster=kwargs.get("k_per_cluster", 5), seed=kwargs.get("seed", 0))
    if method in {"within_group", "within-group", "withingroup"}:
        return within_group_candidates(
            records, embeddings, group_key=kwargs.get("group_key", "instance_id")
        )
    raise ValueError(f"Unknown candidate_gen method: {method}")
