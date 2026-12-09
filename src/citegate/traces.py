"""Trace JSONL ingestion adapter for offline replay of logged RAG & OpenAI responses."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from citegate.schemas import Decision, EvalCase, ModelResponse
from citegate.verifier import extract_citations

_ABSTAIN_PREFIX = re.compile(r"^\s*ABSTAIN\s*:\s*(.+?)\s*$", re.IGNORECASE | re.DOTALL)


class TraceLoadError(ValueError):
    """Raised when a JSONL trace file is malformed or violates the replay contract."""


def _parse_text_to_response(
    text: str,
    *,
    explicit_cited_ids: list[str] | None,
    latency_ms: float,
    prompt_tokens: int,
    completion_tokens: int,
    cost_usd: float,
) -> ModelResponse:
    stripped = text.strip()
    if not stripped:
        return ModelResponse(
            decision=Decision.ABSTAINED,
            abstention_reason="empty_trace_response",
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
        )

    abstain_match = _ABSTAIN_PREFIX.match(stripped)
    if abstain_match:
        reason = abstain_match.group(1).strip() or "model_abstained"
        return ModelResponse(
            decision=Decision.ABSTAINED,
            abstention_reason=reason,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
        )

    cited_ids = (
        list(explicit_cited_ids) if explicit_cited_ids is not None else extract_citations(stripped)
    )
    return ModelResponse(
        decision=Decision.ANSWERED,
        answer=stripped,
        cited_chunk_ids=cited_ids,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=cost_usd,
    )


def _extract_openai_content_and_usage(
    raw_response: dict[str, Any],
    *,
    line_no: int,
) -> tuple[str, int, int]:
    choices = raw_response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise TraceLoadError(f"line {line_no}: OpenAI response missing non-empty 'choices' list")
    first = choices[0]
    if not isinstance(first, dict):
        raise TraceLoadError(f"line {line_no}: OpenAI response choices[0] must be an object")
    message = first.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise TraceLoadError(f"line {line_no}: OpenAI response missing choices[0].message.content")
    usage = raw_response.get("usage")
    prompt_tokens = 0
    completion_tokens = 0
    if isinstance(usage, dict):
        raw_prompt = usage.get("prompt_tokens", 0)
        raw_completion = usage.get("completion_tokens", 0)
        if isinstance(raw_prompt, int) and raw_prompt >= 0:
            prompt_tokens = raw_prompt
        if isinstance(raw_completion, int) and raw_completion >= 0:
            completion_tokens = raw_completion
    return message["content"], prompt_tokens, completion_tokens


def _parse_trace_record(record: dict[str, Any], *, line_no: int) -> tuple[str, ModelResponse]:
    case_id = record.get("case_id")
    if not isinstance(case_id, str) or not case_id.strip():
        raise TraceLoadError(f"line {line_no}: missing non-empty string 'case_id'")

    raw_latency = record.get("latency_ms", 0.0)
    raw_cost = record.get("cost_usd", 0.0)
    if not isinstance(raw_latency, (int, float)) or raw_latency < 0:
        raise TraceLoadError(f"line {line_no}: 'latency_ms' must be a non-negative number")
    if not isinstance(raw_cost, (int, float)) or raw_cost < 0:
        raise TraceLoadError(f"line {line_no}: 'cost_usd' must be a non-negative number")

    latency_ms = float(raw_latency)
    cost_usd = float(raw_cost)

    explicit_cited: list[str] | None = None
    if "cited_chunk_ids" in record and record["cited_chunk_ids"] is not None:
        raw_cited = record["cited_chunk_ids"]
        if not isinstance(raw_cited, list) or not all(isinstance(c, str) for c in raw_cited):
            raise TraceLoadError(f"line {line_no}: 'cited_chunk_ids' must be a list of strings")
        explicit_cited = list(raw_cited)

    # Format 1: Wrapped OpenAI chat-completions payload (`response: {choices: [...], usage: {...}}`)
    if "response" in record and isinstance(record["response"], dict):
        content, prompt_tokens, completion_tokens = _extract_openai_content_and_usage(
            record["response"], line_no=line_no
        )
        return (
            case_id,
            _parse_text_to_response(
                content,
                explicit_cited_ids=explicit_cited,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost_usd,
            ),
        )

    # Format 2: Direct CiteGate record (`decision` / `answer` / `abstention_reason`)
    prompt_tokens = int(record.get("prompt_tokens", 0))
    completion_tokens = int(record.get("completion_tokens", 0))
    if prompt_tokens < 0 or completion_tokens < 0:
        raise TraceLoadError(f"line {line_no}: token counts must be non-negative integers")

    raw_decision = record.get("decision")
    if raw_decision is not None:
        try:
            decision = Decision(str(raw_decision))
        except ValueError as exc:
            raise TraceLoadError(
                f"line {line_no}: invalid decision {raw_decision!r} "
                "(expected 'answered' or 'abstained')"
            ) from exc
        if decision is Decision.ABSTAINED:
            reason = record.get("abstention_reason")
            if not isinstance(reason, str) or not reason.strip():
                raise TraceLoadError(
                    f"line {line_no}: abstained trace record requires non-empty 'abstention_reason'"
                )
            return (
                case_id,
                ModelResponse(
                    decision=Decision.ABSTAINED,
                    abstention_reason=reason.strip(),
                    latency_ms=latency_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cost_usd=cost_usd,
                ),
            )
        answer = record.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise TraceLoadError(
                f"line {line_no}: answered trace record requires non-empty 'answer'"
            )
        cited_ids = (
            explicit_cited if explicit_cited is not None else extract_citations(answer.strip())
        )
        return (
            case_id,
            ModelResponse(
                decision=Decision.ANSWERED,
                answer=answer.strip(),
                cited_chunk_ids=cited_ids,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost_usd,
            ),
        )

    # Format 3: Minimal flat trace (`case_id` + `answer` or `content` string, with ABSTAIN: support)
    flat_text = record.get("answer") if "answer" in record else record.get("content")
    if isinstance(flat_text, str):
        return (
            case_id,
            _parse_text_to_response(
                flat_text,
                explicit_cited_ids=explicit_cited,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost_usd,
            ),
        )

    raise TraceLoadError(
        f"line {line_no}: trace record must include 'response', 'decision', 'answer', or 'content'"
    )


def load_trace_jsonl(path: Path) -> dict[str, ModelResponse]:
    """Load a JSONL file of logged RAG/LLM traces indexed by `case_id` (fail-closed)."""
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    responses: dict[str, ModelResponse] = {}
    for line_no, raw_line in enumerate(raw_lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise TraceLoadError(f"line {line_no}: invalid JSON: {exc.msg}") from exc
        if not isinstance(parsed, dict):
            raise TraceLoadError(f"line {line_no}: expected JSON object per line")
        case_id, model_response = _parse_trace_record(parsed, line_no=line_no)
        if case_id in responses:
            raise TraceLoadError(f"line {line_no}: duplicate case_id {case_id!r}")
        responses[case_id] = model_response

    if not responses:
        raise TraceLoadError(f"{path}: trace file contains no records")
    return responses


class ReplayTraceProvider:
    """Offline `AnswerProvider` that replays logged RAG/OpenAI trace responses by `case_id`."""

    def __init__(
        self,
        responses_by_case_id: dict[str, ModelResponse],
        *,
        name: str = "trace-replay",
        strict: bool = True,
    ) -> None:
        self._responses = dict(responses_by_case_id)
        self._name = name
        self._strict = strict

    @classmethod
    def from_jsonl(
        cls,
        path: Path,
        *,
        name: str | None = None,
        strict: bool = True,
    ) -> ReplayTraceProvider:
        responses = load_trace_jsonl(path)
        return cls(responses, name=name or f"trace:{path.stem}", strict=strict)

    @property
    def name(self) -> str:
        return self._name

    def answer(self, case: EvalCase) -> ModelResponse:
        if case.case_id in self._responses:
            return self._responses[case.case_id]
        if self._strict:
            raise TraceLoadError(
                f"trace provider {self._name!r} is missing response for case_id {case.case_id!r}"
            )
        return ModelResponse(
            decision=Decision.ABSTAINED,
            abstention_reason="missing_trace_record",
            latency_ms=0.0,
        )
