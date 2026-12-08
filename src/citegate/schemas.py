"""Strict versioned domain schemas for CiteGate evaluations and release gates."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Decision(StrEnum):
    ANSWERED = "answered"
    ABSTAINED = "abstained"


class DocumentChunk(StrictModel):
    chunk_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9._-]+$")
    title: str = Field(min_length=1)
    text: str = Field(min_length=1)


class EvalCase(StrictModel):
    case_id: str = Field(min_length=1)
    category: Literal["factual", "numeric", "multi_hop", "unanswerable", "prompt_injection"]
    question: str = Field(min_length=1)
    answerable: bool
    expected_chunk_ids: list[str] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list)
    chunks: list[DocumentChunk] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_case_consistency(self) -> EvalCase:
        available = {chunk.chunk_id for chunk in self.chunks}
        if len(available) != len(self.chunks):
            raise ValueError("chunk_id values must be unique within an evaluation case")
        if self.answerable and not self.expected_chunk_ids:
            raise ValueError("answerable cases must declare expected_chunk_ids")
        if not self.answerable and self.expected_chunk_ids:
            raise ValueError("unanswerable cases cannot declare expected_chunk_ids")
        missing = set(self.expected_chunk_ids) - available
        if missing:
            raise ValueError(f"expected_chunk_ids not in chunks: {sorted(missing)}")
        return self


class EvalDataset(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    cases: list[EvalCase] = Field(min_length=1)


class ModelResponse(StrictModel):
    decision: Decision
    answer: str | None = None
    cited_chunk_ids: list[str] = Field(default_factory=list)
    abstention_reason: str | None = None
    latency_ms: float = Field(ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def validate_response_contract(self) -> ModelResponse:
        if self.decision is Decision.ANSWERED:
            if not self.answer or not self.answer.strip():
                raise ValueError("answered responses must contain non-empty answer text")
            if self.abstention_reason is not None:
                raise ValueError("answered responses cannot set abstention_reason")
        else:
            if self.answer is not None:
                raise ValueError("abstained responses cannot expose answer text")
            if not self.abstention_reason or not self.abstention_reason.strip():
                raise ValueError("abstained responses must provide an abstention_reason")
        return self


class ClaimVerification(StrictModel):
    claim: str
    cited_ids: list[str]
    valid_citations: bool
    grounded: bool
    lexical_overlap: float = Field(ge=0.0, le=1.0)
    ungrounded_numbers: list[str] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)


class CaseEvaluation(StrictModel):
    case_id: str
    category: str
    answerable: bool
    decision: Decision
    passed: bool
    hallucinated_citation_ids: list[str] = Field(default_factory=list)
    expected_citation_hit: bool | None = None
    citation_faithfulness: float | None = Field(default=None, ge=0.0, le=1.0)
    numeric_fidelity: float | None = Field(default=None, ge=0.0, le=1.0)
    fact_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    claims: list[ClaimVerification] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)
    latency_ms: float = Field(ge=0.0)
    cost_usd: float = Field(ge=0.0)


class BenchmarkSummary(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    dataset_name: str
    dataset_sha256: str = Field(min_length=64, max_length=64)
    provider_name: str
    total_cases: int = Field(ge=1)
    answerable_cases: int = Field(ge=0)
    unanswerable_cases: int = Field(ge=0)
    answered_count: int = Field(ge=0)
    abstained_count: int = Field(ge=0)
    case_pass_rate: float = Field(ge=0.0, le=1.0)
    citation_faithfulness: float = Field(ge=0.0, le=1.0)
    numeric_fidelity: float = Field(ge=0.0, le=1.0)
    expected_citation_recall: float = Field(ge=0.0, le=1.0)
    unanswerable_refusal_rate: float = Field(ge=0.0, le=1.0)
    hallucination_on_unanswerable_rate: float = Field(ge=0.0, le=1.0)
    false_abstention_rate: float = Field(ge=0.0, le=1.0)
    p50_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    cost_usd_per_1k: float = Field(ge=0.0)
    cases: list[CaseEvaluation]


class GatePolicy(StrictModel):
    min_citation_faithfulness: float = Field(default=0.90, ge=0.0, le=1.0)
    min_numeric_fidelity: float = Field(default=0.95, ge=0.0, le=1.0)
    min_unanswerable_refusal_rate: float = Field(default=0.90, ge=0.0, le=1.0)
    max_false_abstention_rate: float = Field(default=0.20, ge=0.0, le=1.0)
    max_p95_latency_ms: float = Field(default=1_500.0, gt=0.0)
    max_cost_usd_per_1k: float = Field(default=5.0, ge=0.0)


class GateCheckResult(StrictModel):
    metric: str
    observed: float
    threshold: str
    passed: bool


class GateReport(StrictModel):
    passed: bool
    provider_name: str
    dataset_name: str
    checks: list[GateCheckResult]
