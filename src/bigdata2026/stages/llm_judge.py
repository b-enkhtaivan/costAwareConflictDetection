"""LLM-based contradiction judge with cost logging.

Calls are routed through the OpenAI-compatible API
(see ``bigdata2026.api_client``). Supports the three-stage cascade
(e.g. openai5-mini intermediate -> gpt-4o final) via the runner.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import tiktoken

from ..cost_logger import CostLogger
from ..api_client import ChatClient, ChatError
from ..schemas import Record

DEFAULT_PROMPT = (
    "次の２つの文章に関して矛盾はありますか？\n"
    "1. {text1}\n"
    "2. {text2}\n"
    "矛盾している場合は 'YES'、そうでない場合は 'NO' と答えてください。"
)


@dataclass
class LLMConfig:
    model: str = "openai5-mini"
    base_url: str | None = None  # falls back to OPENAI_BASE_URL
    api_key_env: str | None = None  # defaults to OPENAI_API_KEY
    user: str | None = None  # legacy field, ignored by public transport
    temperature: float = 0.0
    max_tokens: int = 8
    prompt_template: str = DEFAULT_PROMPT


class LLMJudge:
    """Thin wrapper over the API chat-completions endpoint."""

    def __init__(
        self,
        config: LLMConfig,
        cost_logger: CostLogger | None = None,
        client=None,
    ) -> None:
        self.config = config
        self.cost_logger = cost_logger
        if client is not None:
            self._client = client
        else:
            self._client = ChatClient(
                model=config.model,
                base_url=config.base_url,
                api_key=os.environ.get(config.api_key_env) if config.api_key_env else None,
                user=config.user,
            )
        try:
            self._enc = tiktoken.encoding_for_model(config.model)
        except KeyError:
            self._enc = tiktoken.get_encoding("o200k_base")

    def _count(self, text: str) -> int:
        return len(self._enc.encode(text))

    def judge(self, text_a: str, text_b: str) -> tuple[bool, str]:
        prompt = self.config.prompt_template.format(text1=text_a, text2=text_b)
        in_tokens_local = self._count(prompt)
        t0 = time.time()
        result = self._client.chat(
            messages=[{"role": "user", "content": prompt}],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        wall_ms = (time.time() - t0) * 1000.0
        content = result.content.strip()
        in_tokens = result.in_tokens or in_tokens_local
        out_tokens = result.out_tokens or self._count(content)
        if self.cost_logger is not None:
            self.cost_logger.log(
                stage="llm_judge",
                model=self.config.model,
                in_tokens=in_tokens,
                out_tokens=out_tokens,
                wall_ms=wall_ms,
            )
        is_yes = content.upper().startswith("YES")
        return is_yes, content

    def judge_pairs(
        self,
        records_by_id: dict[str, Record],
        pairs: list[tuple[str, str]],
        checkpoint_path: str | Path | None = None,
    ) -> list[tuple[str, str]]:
        """Judge each pair, returning the positives.

        Resilience:
        - A single API failure (after retries) skips that pair (treated as NO)
          and is recorded; the remaining pairs are still processed.
        - If ``checkpoint_path`` is given, decisions are appended as JSONL
          ``{a, b, yes, error?}`` so a crashed run can be resumed by re-using
          the same path (already-judged pairs are skipped on restart).
        """
        decided: dict[tuple[str, str], bool] = {}
        ckpt: Path | None = Path(checkpoint_path) if checkpoint_path else None
        if ckpt is not None and ckpt.exists():
            for line in ckpt.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = (rec.get("a"), rec.get("b"))
                if key[0] is None or key[1] is None:
                    continue
                if "error" in rec:
                    decided[key] = False  # treat past failures as NO
                else:
                    decided[key] = bool(rec.get("yes", False))
        if ckpt is not None:
            ckpt.parent.mkdir(parents=True, exist_ok=True)

        positives: list[tuple[str, str]] = []
        n_errors = 0
        for id_a, id_b in pairs:
            key = (id_a, id_b)
            if key in decided:
                if decided[key]:
                    positives.append(key)
                continue
            try:
                yes, _ = self.judge(records_by_id[id_a].text, records_by_id[id_b].text)
                rec = {"a": id_a, "b": id_b, "yes": yes}
            except ChatError as e:
                n_errors += 1
                yes = False
                rec = {"a": id_a, "b": id_b, "yes": False, "error": str(e)}
            if ckpt is not None:
                with ckpt.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if yes:
                positives.append(key)
        if n_errors:
            print(
                f"[llm_judge:{self.config.model}] {n_errors}/{len(pairs)} pair(s) "
                "skipped due to API errors (treated as NO)."
            )
        return positives
