"""Contradiction-type stratification (M7).

Rule-based heuristics tag each pair with one or more types:
  numeric  — digits / numerals differ
  temporal — date / time / year tokens differ
  entity   — proper-noun-like tokens disjoint
  negation — one side has a negation marker the other lacks
  other    — none of the above triggered
"""

from __future__ import annotations

import re
from dataclasses import dataclass

NUM_RE = re.compile(r"\d+(?:[.,]\d+)?|[一二三四五六七八九十百千万億兆]+")
DATE_RE = re.compile(r"\d{1,4}\s*年|\d{1,2}\s*月|\d{1,2}\s*日|\d{4}-\d{2}-\d{2}")
NEGATION_RE = re.compile(r"ない|ません|無し|なし|not |never |no |without ", re.IGNORECASE)
# Rough proper-noun proxy: Katakana runs, uppercase Latin words, "X氏/X社/X県/X市"
ENTITY_RE = re.compile(r"[ァ-ヶー]{2,}|[A-Z][A-Za-z0-9]{2,}|[一-龥]{1,4}(?:氏|社|県|市|区|町|村|国)")


@dataclass
class TypeTags:
    numeric: bool = False
    temporal: bool = False
    entity: bool = False
    negation: bool = False

    @property
    def labels(self) -> list[str]:
        out = []
        if self.numeric:
            out.append("numeric")
        if self.temporal:
            out.append("temporal")
        if self.entity:
            out.append("entity")
        if self.negation:
            out.append("negation")
        if not out:
            out.append("other")
        return out


def classify_pair(text_a: str, text_b: str) -> TypeTags:
    nums_a = set(NUM_RE.findall(text_a))
    nums_b = set(NUM_RE.findall(text_b))
    dates_a = set(DATE_RE.findall(text_a))
    dates_b = set(DATE_RE.findall(text_b))
    ent_a = set(ENTITY_RE.findall(text_a))
    ent_b = set(ENTITY_RE.findall(text_b))
    neg_a = bool(NEGATION_RE.search(text_a))
    neg_b = bool(NEGATION_RE.search(text_b))

    return TypeTags(
        numeric=bool(nums_a ^ nums_b) and bool(nums_a or nums_b),
        temporal=bool(dates_a ^ dates_b) and bool(dates_a or dates_b),
        entity=bool(ent_a) and bool(ent_b) and not (ent_a & ent_b),
        negation=neg_a != neg_b,
    )
