"""Mocked unit tests for OpenAICompatibleProvider and CLI provider resolution."""

from __future__ import annotations

import json
from email.message import Message
from typing import Any
from urllib.error import HTTPError

import pytest

from citegate.cli import main
from citegate.providers import OpenAICompatibleProvider
from citegate.schemas import Decision, DocumentChunk, EvalCase


def _sample_case() -> EvalCase:
    return EvalCase(
        case_id="prov-01",
        category="numeric",
        question="What is the minimum rainfall for paddy?",
        answerable=True,
        expected_chunk_ids=["doc-1"],
        expected_facts=["1,500 mm"],
        chunks=[
            DocumentChunk(
                chunk_id="doc-1",
                title="Paddy Guide",
                text="Paddy requires at least 1,500 mm of annual rainfall.",
            )
        ],
    )


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def test_openai_compatible_provider_answered_with_usage_and_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        captured["url"] = req.full_url
        captured["auth"] = req.get_header("Authorization")
        captured["timeout"] = timeout
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return _FakeHTTPResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                "Paddy requires at least 1,500 mm of annual rainfall [doc-1]."
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 500, "completion_tokens": 200},
            }
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    provider = OpenAICompatibleProvider(
        base_url="https://api.example.test/v1/",
        api_key="sk-test-redacted",
        model="demo-model",
        timeout_seconds=12.5,
        input_cost_per_1m=2.0,
        output_cost_per_1m=8.0,
    )
    assert provider.name == "openai-compatible:demo-model"

    resp = provider.answer(_sample_case())
    assert captured["url"] == "https://api.example.test/v1/chat/completions"
    assert captured["auth"] == "Bearer sk-test-redacted"
    assert captured["timeout"] == 12.5
    assert captured["payload"]["model"] == "demo-model"
    assert captured["payload"]["temperature"] == 0.0

    assert resp.decision == Decision.ANSWERED
    assert resp.cited_chunk_ids == ["doc-1"]
    assert resp.prompt_tokens == 500
    assert resp.completion_tokens == 200
    # (500 * 2.0 + 200 * 8.0) / 1_000_000 = 0.0026
    assert resp.cost_usd == pytest.approx(0.0026)


def test_openai_compatible_provider_abstain_with_reason_and_default_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replies = iter(["ABSTAIN: insufficient evidence in context", "abstain:   "])

    def fake_urlopen(_req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        return _FakeHTTPResponse({"choices": [{"message": {"content": next(replies)}}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    provider = OpenAICompatibleProvider(
        base_url="https://api.example.test/v1",
        api_key="sk-test-redacted",
        model="demo-model",
    )

    first = provider.answer(_sample_case())
    assert first.decision == Decision.ABSTAINED
    assert first.abstention_reason == "insufficient evidence in context"
    assert first.prompt_tokens == 0
    assert first.cost_usd == 0.0

    second = provider.answer(_sample_case())
    assert second.decision == Decision.ABSTAINED
    assert second.abstention_reason == "model_abstained"


def test_openai_compatible_provider_propagates_http_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_urlopen(_req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        raise HTTPError(
            url="https://api.example.test/v1/chat/completions",
            code=429,
            msg="Too Many Requests",
            hdrs=Message(),
            fp=None,
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    provider = OpenAICompatibleProvider(
        base_url="https://api.example.test/v1",
        api_key="sk-test-redacted",
        model="demo-model",
    )
    with pytest.raises(HTTPError):
        provider.answer(_sample_case())


def test_cli_openai_compatible_requires_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CITEGATE_BASE_URL", raising=False)
    monkeypatch.delenv("CITEGATE_API_KEY", raising=False)
    monkeypatch.delenv("CITEGATE_MODEL", raising=False)

    with pytest.raises(SystemExit) as exc:
        main(["eval", "datasets/core_v1.json", "--provider", "openai-compatible"])
    assert exc.value.code == 2
