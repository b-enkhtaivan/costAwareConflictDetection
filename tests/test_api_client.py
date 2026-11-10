import pytest
import requests

from bigdata2026.api_client import ChatClient, ChatError, EmbeddingsClient


class Response:
    status_code = 200

    def __init__(self, data):
        self.data = data

    def json(self):
        return self.data


def test_no_remote_credentials(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        ChatClient("gpt-4.1")


def test_alias_and_payload(monkeypatch):
    seen = {}

    def post(url, **kwargs):
        seen.update(kwargs)
        assert url == "http://localhost:8000/v1/chat/completions"
        return Response({"choices": [{"message": {"content": "YES"}}],
                         "usage": {"prompt_tokens": 10, "completion_tokens": 1}})

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.delenv("MODEL_ALIASES", raising=False)
    client = ChatClient("openai4.1-mini", base_url="http://localhost:8000/v1")
    result = client.chat([{"role": "user", "content": "test"}], max_tokens=8,
                         temperature=0)
    assert result.content == "YES" and result.in_tokens == 10
    assert seen["json"]["model"] == "gpt-4.1-mini"
    assert seen["json"]["max_tokens"] == 8
    assert seen["allow_redirects"] is False


def test_errors_do_not_expose_response(monkeypatch):
    response = Response({"error": "private request"})
    response.status_code = 401
    response.text = "private request and secret credential"
    monkeypatch.setattr(requests, "post", lambda *a, **kw: response)
    client = ChatClient("test", base_url="http://localhost:8000/v1")
    with pytest.raises(ChatError, match=r"^API request failed \(HTTP 401\)$"):
        client.chat([])


def test_embeddings_restore_order(monkeypatch):
    response = Response({"data": [{"index": 1, "embedding": [2.]},
                                   {"index": 0, "embedding": [1.]}]})
    monkeypatch.setattr(requests, "post", lambda *a, **kw: response)
    client = EmbeddingsClient("test", base_url="http://localhost:8000/v1")
    assert client.embed(["a", "b"]) == [[1.], [2.]]


def test_empty_output_is_not_a_negative_prediction(monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *a, **kw:
                        Response({"choices": [{"message": {"content": None}}]}))
    with pytest.raises(ChatError, match="no usable text"):
        ChatClient("test", base_url="http://localhost:8000/v1").chat([])
