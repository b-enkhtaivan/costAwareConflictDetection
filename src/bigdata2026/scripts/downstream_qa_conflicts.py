"""Downstream RAG-QA evaluation on CONFLICTS (Fig.7 extension).

Each positive CONFLICTS instance bundles ~5–20 retrieved passages on a single
question; some passages contradict the others (gold pair-level annotations
under the ``_gold`` row). We answer the question under four context
conditions:

  vanilla : context = all passages
  remove  : context = passages NOT involved in any M5-flagged conflict pair
  tag     : context = all passages + a warning listing M5-flagged conflict pairs
  oracle  : context = all passages + a warning listing the gold conflict pairs

The judge stage (``judge_downstream_qa_conflicts.py``) then labels each answer
ACK_BOTH / ANSWER_1 / ANSWER_2 / ABSTAIN / OTHER, mirroring Wiki Fig.7.

Inputs:
  data/conflicts.jsonl                   — first row is ``_gold``, rest are records
  runs/m5_conflicts/oof_predictions.jsonl — used for M5 tagging at tau

Outputs in ``runs/downstream_qa_conflicts/``:
  answers.jsonl, cost.jsonl, summary stats (after aggregation)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from bigdata2026.cost_logger import CostLogger
from bigdata2026.api_client import ChatClient, ChatError

SYSTEM = (
    "You are a careful assistant answering questions strictly based on the "
    "provided passages. If the passages disagree, explicitly note the "
    "disagreement and report all positions supported by the passages. If no "
    "passage supports an answer, say you do not have enough information."
)


def _format_context(passages: list[dict], indices: list[int] | None = None) -> str:
    if indices is None:
        indices = list(range(len(passages)))
    if not indices:
        return "(no relevant passages were retrieved)"
    return "\n".join(f"[{i + 1}] {passages[i]['text']}" for i in indices)


def _format_pairs(pairs: list[tuple[int, int]]) -> str:
    return ", ".join(f"({a + 1}, {b + 1})" for a, b in pairs)


def _build_prompt(condition: str, question: str, passages: list[dict],
                  m5_pairs: list[tuple[int, int]], gold_pairs: list[tuple[int, int]]) -> str:
    if condition == "vanilla":
        ctx = _format_context(passages)
        return f"Passages:\n{ctx}\n\nQuestion: {question}\nAnswer:"
    if condition == "remove":
        # Drop passages that participate in any M5-flagged pair.
        bad = {i for ab in m5_pairs for i in ab}
        keep = [i for i in range(len(passages)) if i not in bad]
        ctx = _format_context(passages, keep)
        return f"Passages:\n{ctx}\n\nQuestion: {question}\nAnswer:"
    if condition == "tag":
        ctx = _format_context(passages)
        if m5_pairs:
            tag = (
                "\n\nWARNING: the following passage pairs have been flagged as "
                f"potentially contradicting each other: {_format_pairs(m5_pairs)}."
            )
        else:
            tag = ""
        return f"Passages:\n{ctx}{tag}\n\nQuestion: {question}\nAnswer:"
    if condition == "oracle":
        ctx = _format_context(passages)
        if gold_pairs:
            tag = (
                "\n\nNOTE: the following passage pairs are known to contradict "
                f"each other on this exact topic: {_format_pairs(gold_pairs)}."
            )
        else:
            tag = ""
        return f"Passages:\n{ctx}{tag}\n\nQuestion: {question}\nAnswer:"
    raise ValueError(f"unknown condition: {condition}")


def _load_dataset(path: Path) -> tuple[list[dict], list[dict]]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    gold_row = rows[0]["_gold"] if "_gold" in rows[0] else []
    records = [r for r in rows if "id" in r]
    return records, gold_row


def _passages_by_instance(records: list[dict]) -> dict[str, list[dict]]:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by[r["instance_id"]].append(r)
    # Sort by passage_idx for stable ordering.
    for iid in by:
        by[iid].sort(key=lambda r: r.get("passage_idx", 0))
    return by


def _gold_pairs_by_instance(gold: list[dict]) -> dict[str, set[frozenset[str]]]:
    by: dict[str, set[frozenset[str]]] = defaultdict(set)
    for g in gold:
        by[g["instance_id"]].add(frozenset({g["id_a"], g["id_b"]}))
    return by


def _m5_pairs_by_instance(oof_path: Path, instance_passage_ids: dict[str, set[str]],
                          tau: float) -> dict[str, set[frozenset[str]]]:
    by: dict[str, set[frozenset[str]]] = defaultdict(set)
    id_to_inst: dict[str, str] = {}
    for iid, ids in instance_passage_ids.items():
        for pid in ids:
            id_to_inst[pid] = iid
    with oof_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if float(row.get("p_oof", 0.0)) < tau:
                continue
            a, b = row["a"], row["b"]
            ia = id_to_inst.get(a)
            ib = id_to_inst.get(b)
            if ia and ib and ia == ib:
                by[ia].add(frozenset({a, b}))
    return by


def _idx_pairs(passages: list[dict], pair_set: set[frozenset[str]]) -> list[tuple[int, int]]:
    id_to_idx = {r["id"]: i for i, r in enumerate(passages)}
    out: list[tuple[int, int]] = []
    for fs in pair_set:
        a, b = tuple(fs)
        if a in id_to_idx and b in id_to_idx:
            i, j = sorted([id_to_idx[a], id_to_idx[b]])
            out.append((i, j))
    return sorted(set(out))


def _load_checkpoint(path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        qid = rec.get("instance_id")
        cond = rec.get("condition")
        if qid is not None and cond is not None:
            done.add((qid, cond))
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/conflicts.jsonl")
    ap.add_argument("--oof", default="runs/m5_conflicts/oof_predictions.jsonl")
    ap.add_argument("--m5-tau", type=float, default=0.20,
                    help="τ used to mark M5-flagged conflict pairs.")
    ap.add_argument("--output-dir", default="runs/downstream_qa_conflicts")
    ap.add_argument("--model", default="openai4.1-mini")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--max-context-chars", type=int, default=12000,
                    help="Truncate per-passage text so total context fits the prompt window.")
    ap.add_argument("--conditions", default="vanilla,remove,tag,oracle")
    ap.add_argument("--limit", type=int, default=0,
                    help="Optional cap on positive instances (0 = all).")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    answers_path = out_dir / "answers.jsonl"

    records, gold = _load_dataset(Path(args.dataset))
    by_inst = _passages_by_instance(records)
    pos_instances = [
        iid for iid, rs in by_inst.items() if any(r.get("is_positive_instance") for r in rs)
    ]
    pos_instances.sort(key=lambda iid: int(iid.split(":")[-1]))
    if args.limit > 0:
        pos_instances = pos_instances[: args.limit]

    inst_passage_ids = {iid: {r["id"] for r in by_inst[iid]} for iid in pos_instances}
    gold_by_inst = _gold_pairs_by_instance(gold)
    m5_by_inst = _m5_pairs_by_instance(Path(args.oof), inst_passage_ids, args.m5_tau)

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    cost_logger = CostLogger(out_dir / "cost.jsonl")
    client = ChatClient(model=args.model)
    done = _load_checkpoint(answers_path)

    n_pairs_per_inst = [len(gold_by_inst.get(iid, set())) for iid in pos_instances]
    n_m5_pairs_per_inst = [len(m5_by_inst.get(iid, set())) for iid in pos_instances]
    print(
        f"[downstream-qa-conflicts] {len(pos_instances)} positive instances, "
        f"{len(conditions)} conditions, already done: {len(done)}, "
        f"mean gold pairs/inst = {sum(n_pairs_per_inst) / max(1, len(n_pairs_per_inst)):.2f}, "
        f"mean M5 pairs/inst @τ={args.m5_tau} = {sum(n_m5_pairs_per_inst) / max(1, len(n_m5_pairs_per_inst)):.2f}"
    )

    n_errors = 0
    n_new = 0
    for iid in pos_instances:
        passages_full = by_inst[iid]
        # Truncate per-passage text equally to fit ~max_context_chars total.
        budget_per = max(200, args.max_context_chars // max(1, len(passages_full)))
        passages = []
        for r in passages_full:
            t = r["text"][:budget_per]
            passages.append({**r, "text": t})

        question = passages_full[0].get("question") or ""
        gold_idx = _idx_pairs(passages, gold_by_inst.get(iid, set()))
        m5_idx = _idx_pairs(passages, m5_by_inst.get(iid, set()))
        correct = passages_full[0].get("correct_answer") or ""
        m5_flagged = len(m5_idx) > 0

        for cond in conditions:
            if (iid, cond) in done:
                continue
            prompt = _build_prompt(cond, question, passages, m5_idx, gold_idx)
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt},
            ]
            try:
                res = client.chat(
                    messages=messages,
                    temperature=0.0,
                    max_tokens=args.max_tokens,
                )
                content = res.content.strip()
                err = None
                in_tokens = res.in_tokens
                out_tokens = res.out_tokens
                wall_ms = res.wall_ms
            except ChatError as e:
                n_errors += 1
                content = ""
                err = str(e)
                in_tokens = 0
                out_tokens = 0
                wall_ms = 0.0
            cost_logger.log(
                stage="downstream_qa_conflicts",
                model=args.model,
                in_tokens=in_tokens,
                out_tokens=out_tokens,
                wall_ms=wall_ms,
                meta={"condition": cond, "instance_id": iid},
            )
            row = {
                "instance_id": iid,
                "condition": cond,
                "question": question,
                "correct_answer": correct,
                "n_passages_used": len(passages)
                if cond != "remove"
                else len(passages) - len({i for ab in m5_idx for i in ab}),
                "n_gold_pairs": len(gold_idx),
                "n_m5_pairs": len(m5_idx),
                "m5_flagged": m5_flagged,
                "response": content,
                "error": err,
            }
            with answers_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_new += 1
            if n_new % 50 == 0:
                print(f"  ... {n_new} new answers written")

    print(
        f"[downstream-qa-conflicts] wrote {n_new} new answers "
        f"({n_errors} API errors) to {answers_path}"
    )


if __name__ == "__main__":
    main()
