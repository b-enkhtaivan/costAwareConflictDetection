"""NLI-based contradiction filter (uni- and bi-directional).

Splits each record into sentences, runs sentence-pair NLI in both directions
(when direction="bi"), aggregates contradiction probabilities (max / mean / topp),
and returns a score per (record_i, record_j) candidate pair.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ..cost_logger import CostLogger
from ..schemas import Record

_SENT_SPLIT_RE = re.compile(r"(?<=[。．\.!?！？])\s*")


def _split_sentences(text: str) -> list[str]:
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    return sents or [text.strip()]


@dataclass
class NLIConfig:
    model_name: str = "Formzu/bert-base-japanese-jsnli"
    direction: str = "uni"  # "uni" | "bi"
    aggregation: str = "max"  # "max" | "mean" | "topp"
    topp: float = 0.2
    contradiction_label_index: int | None = None  # auto-detected if None
    threshold: float = 0.7
    device: str | None = None
    batch_size: int = 32


class NLIFilter:
    def __init__(self, config: NLIConfig, cost_logger: CostLogger | None = None) -> None:
        self.config = config
        self.cost_logger = cost_logger
        self.device = config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(config.model_name).to(self.device)
        self.model.eval()
        self.contra_idx = config.contradiction_label_index
        if self.contra_idx is None:
            self.contra_idx = self._detect_contradiction_index()

    def _detect_contradiction_index(self) -> int:
        id2label = getattr(self.model.config, "id2label", {}) or {}
        for idx, name in id2label.items():
            if "contradict" in str(name).lower() or str(name).lower() in {"矛盾"}:
                return int(idx)
        # Fallback to common convention (entail=0, neutral=1, contradiction=2)
        return 2

    @torch.inference_mode()
    def _contradiction_probs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        out = np.zeros(len(pairs), dtype=np.float32)
        bs = self.config.batch_size
        for start in range(0, len(pairs), bs):
            batch = pairs[start : start + bs]
            premises = [a for a, _ in batch]
            hypotheses = [b for _, b in batch]
            enc = self.tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=256,
            ).to(self.device)
            t0 = time.time()
            logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            wall_ms = (time.time() - t0) * 1000.0
            out[start : start + len(batch)] = probs[:, self.contra_idx]
            if self.cost_logger is not None:
                self.cost_logger.log(
                    stage="nli",
                    model=self.config.model_name,
                    in_tokens=int(enc["input_ids"].numel()),
                    out_tokens=0,
                    wall_ms=wall_ms,
                    meta={"batch_size": len(batch)},
                )
        return out

    def _aggregate(self, probs: np.ndarray) -> float:
        if probs.size == 0:
            return 0.0
        if self.config.aggregation == "max":
            return float(probs.max())
        if self.config.aggregation == "mean":
            return float(probs.mean())
        if self.config.aggregation == "topp":
            n = max(1, int(np.ceil(self.config.topp * probs.size)))
            return float(np.sort(probs)[-n:].mean())
        raise ValueError(f"Unknown aggregation: {self.config.aggregation}")

    def score_pairs(
        self,
        records_by_id: dict[str, Record],
        candidate_pairs: list[tuple[str, str]],
    ) -> dict[tuple[str, str], float]:
        scores: dict[tuple[str, str], float] = {}
        for id_a, id_b in candidate_pairs:
            sents_a = _split_sentences(records_by_id[id_a].text)
            sents_b = _split_sentences(records_by_id[id_b].text)
            pairs = [(sa, sb) for sa in sents_a for sb in sents_b]
            if self.config.direction == "bi":
                pairs += [(sb, sa) for sa in sents_a for sb in sents_b]
            probs = self._contradiction_probs(pairs)
            scores[(id_a, id_b)] = self._aggregate(probs)
        return scores

    def filter_pairs(
        self,
        records_by_id: dict[str, Record],
        candidate_pairs: list[tuple[str, str]],
    ) -> list[tuple[tuple[str, str], float]]:
        scored = self.score_pairs(records_by_id, candidate_pairs)
        return [(p, s) for p, s in scored.items() if s >= self.config.threshold]
