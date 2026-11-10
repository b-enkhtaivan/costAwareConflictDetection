"""Unified JSONL cost logger for all LLM / NLI calls.

Each call appends one line with:
{stage, model, in_tokens, out_tokens, usd, wall_ms, meta}
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# USD per 1M tokens. Update as pricing changes; documented in the paper.
PRICE_PER_M_TOKENS: dict[str, tuple[float, float]] = {
    # model: (input_usd_per_M, output_usd_per_M)
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "openai4o-mini": (0.15, 0.60),  # API deployment alias for gpt-4o-mini
    "openai4.1-mini": (0.40, 1.60),  # API deployment alias for gpt-4.1-mini
    "gpt-4.1": (2.00, 8.00),
    "openai4.1": (2.00, 8.00),  # API deployment alias for gpt-4.1
    "openai5-mini": (0.0, 0.0),  # historical alias without a priced rate; report tokens only
    "qwen2.5-72b-instruct": (0.0, 0.0),  # self-hosted; report tokens only
}


def estimate_usd(model: str, in_tokens: int, out_tokens: int) -> float:
    key = model.lower()
    if key not in PRICE_PER_M_TOKENS:
        return 0.0
    in_price, out_price = PRICE_PER_M_TOKENS[key]
    return (in_tokens * in_price + out_tokens * out_price) / 1_000_000.0


@dataclass
class CostLogger:
    path: Path
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    def log(
        self,
        *,
        stage: str,
        model: str,
        in_tokens: int,
        out_tokens: int,
        wall_ms: float,
        meta: dict[str, Any] | None = None,
    ) -> None:
        record = {
            "ts": time.time(),
            "stage": stage,
            "model": model,
            "in_tokens": int(in_tokens),
            "out_tokens": int(out_tokens),
            "usd": estimate_usd(model, in_tokens, out_tokens),
            "wall_ms": float(wall_ms),
            "meta": meta or {},
        }
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def summary(self) -> dict[str, Any]:
        agg: dict[str, dict[str, float]] = {}
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                key = f"{r['stage']}::{r['model']}"
                a = agg.setdefault(
                    key,
                    {"calls": 0, "in_tokens": 0, "out_tokens": 0, "usd": 0.0, "wall_ms": 0.0},
                )
                a["calls"] += 1
                a["in_tokens"] += r["in_tokens"]
                a["out_tokens"] += r["out_tokens"]
                a["usd"] += r["usd"]
                a["wall_ms"] += r["wall_ms"]
        return agg
