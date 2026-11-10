"""Local vLLM adapter using the public, sanitized REST transport."""
import os

from .api_client import ChatClient, ChatResult as VLLMChatResult


class VLLMChatClient(ChatClient):
    def __init__(self, model, base_url=None, api_key=None, max_retries=3, timeout=300.0):
        super().__init__(model=model,
                         base_url=base_url or os.environ.get("VLLM_BASE_URL")
                         or "http://localhost:8000/v1",
                         api_key=api_key or os.environ.get("VLLM_API_KEY") or "EMPTY",
                         max_retries=max_retries, timeout=timeout)

    def chat(self, messages, *, max_completion_tokens=None, max_tokens=None, **kwargs):
        return super().chat(messages, max_tokens=(max_completion_tokens
                            if max_completion_tokens is not None else max_tokens), **kwargs)
