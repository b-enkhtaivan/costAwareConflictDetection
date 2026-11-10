"""Core data schemas used across the pipeline."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Record(BaseModel):
    """A single document/chunk record in the RAG corpus."""

    id: str
    text: str
    file_name: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class ContradictionPair(BaseModel):
    """A gold or predicted contradiction between two records."""

    id_a: str
    id_b: str
    score: float | None = None  # filter / judge score, if applicable
    source: str | None = None  # e.g., "gold", "nli", "llm_mini", "llm_strong"


class Dataset(BaseModel):
    """Container returned by every dataset loader."""

    name: str
    records: list[Record]
    gold_pairs: list[ContradictionPair]

    def gold_set(self) -> set[frozenset[str]]:
        return {frozenset({p.id_a, p.id_b}) for p in self.gold_pairs}


class RunConfig(BaseModel):
    """YAML-driven configuration for a single pipeline run."""

    name: str
    dataset: dict[str, Any]
    candidate_gen: dict[str, Any]
    nli_filter: dict[str, Any] | None = None
    learned_filter: dict[str, Any] | None = None
    llm_judge: dict[str, Any]
    output_dir: str = "runs"
    seed: int = 0
