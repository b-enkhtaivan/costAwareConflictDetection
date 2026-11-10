"""Cost-quality Pareto curves from a directory of run summaries.

Each run writes `runs/<name>/summary.json` and `runs/<name>/cost.jsonl`.
This module aggregates them and identifies the Pareto-optimal frontier in
the (USD, F1) plane (lower USD + higher F1 dominates).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RunPoint:
    name: str
    f1: float
    usd: float
    tokens: int
    latency_ms: float


def _load_summary(summary_path: Path) -> RunPoint | None:
    if not summary_path.exists():
        return None
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    usd = 0.0
    tokens = 0
    latency = 0.0
    for entry in (s.get("cost") or {}).values():
        usd += entry.get("usd", 0.0)
        tokens += int(entry.get("in_tokens", 0)) + int(entry.get("out_tokens", 0))
        latency += entry.get("wall_ms", 0.0)
    return RunPoint(name=s["name"], f1=float(s["f1"]), usd=usd, tokens=tokens, latency_ms=latency)


def load_runs(runs_dir: str | Path) -> list[RunPoint]:
    runs_dir = Path(runs_dir)
    out: list[RunPoint] = []
    for d in sorted(runs_dir.iterdir()):
        if not d.is_dir():
            continue
        rp = _load_summary(d / "summary.json")
        if rp is not None:
            out.append(rp)
    return out


def pareto_front(points: list[RunPoint]) -> list[RunPoint]:
    """Return points not dominated by any other in (lower USD, higher F1)."""
    front: list[RunPoint] = []
    for p in points:
        dominated = False
        for q in points:
            if q is p:
                continue
            if q.usd <= p.usd and q.f1 >= p.f1 and (q.usd < p.usd or q.f1 > p.f1):
                dominated = True
                break
        if not dominated:
            front.append(p)
    return sorted(front, key=lambda x: x.usd)
