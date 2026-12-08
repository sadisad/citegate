"""Deterministic, model-free citation and numeric-fidelity verification."""

from __future__ import annotations

import re

from citegate.schemas import (
    CaseEvaluation,
    ClaimVerification,
    Decision,
    DocumentChunk,
    EvalCase,
    ModelResponse,
)

_CITATION_PATTERN = re.compile(r"\[([A-Za-z0-9._-]+)\]")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_PATTERN = re.compile(r"[a-z0-9]+")
_NUMBER_PATTERN = re.compile(r"(?<![A-Za-z0-9_])(?:\d+(?:,\d{3})*(?:\.\d+)?%?)(?![A-Za-z0-9_])")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)


def extract_citations(text: str) -> list[str]:
    """Return unique inline [chunk_id] references in appearance order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _CITATION_PATTERN.finditer(text):
        cid = match.group(1)
        if cid not in seen:
            seen.add(cid)
            ordered.append(cid)
    return ordered


_NON_PLURAL_US: frozenset[str] = frozenset(
    {
        "bonus",
        "campus",
        "census",
        "corpus",
        "focus",
        "genus",
        "minus",
        "nexus",
        "plus",
        "radius",
        "status",
        "thus",
        "virus",
    }
)


def _normalize_token(token: str) -> str:
    """Fold regular English plurals (including short nouns like cpus -> cpu) deterministically."""
    if (
        len(token) >= 4
        and token.endswith("s")
        and not token.endswith(("ss", "is"))
        and token not in _NON_PLURAL_US
    ):
        return token[:-1]
    return token


def content_tokens(text: str) -> set[str]:
    """Extract normalized non-stopword alphanumeric tokens."""
    cleaned = _CITATION_PATTERN.sub(" ", text).lower()
    return {
        _normalize_token(tok)
        for tok in _WORD_PATTERN.findall(cleaned)
        if len(tok) > 1 and tok not in _STOPWORDS
    }


def extract_numbers(text: str) -> set[str]:
    """Extract normalized numeric tokens (preserving % suffixes, stripping thousands commas)."""
    cleaned = _CITATION_PATTERN.sub(" ", text)
    return {match.group(0).replace(",", "") for match in _NUMBER_PATTERN.finditer(cleaned)}


def split_claims(answer: str) -> list[str]:
    """Split an answer into non-empty sentence-level claims."""
    parts = [segment.strip() for segment in _SENTENCE_SPLIT.split(answer.strip())]
    return [part for part in parts if part]


def verify_claim(
    claim: str,
    chunks_by_id: dict[str, DocumentChunk],
    *,
    fallback_cited_ids: list[str],
    min_overlap: float = 0.45,
) -> ClaimVerification:
    """Verify a single claim strictly against the chunk(s) it cites."""
    inline_ids = extract_citations(claim)
    cited_ids = inline_ids if inline_ids else list(fallback_cited_ids)
    findings: list[str] = []

    if not cited_ids:
        findings.append("missing_citation")
        return ClaimVerification(
            claim=claim,
            cited_ids=[],
            valid_citations=False,
            grounded=False,
            lexical_overlap=0.0,
            ungrounded_numbers=sorted(extract_numbers(claim)),
            findings=findings,
        )

    unknown = [cid for cid in cited_ids if cid not in chunks_by_id]
    valid_citations = not unknown
    if unknown:
        findings.append("hallucinated_citation_id")

    cited_text = " ".join(
        f"{chunks_by_id[cid].title} {chunks_by_id[cid].text}"
        for cid in cited_ids
        if cid in chunks_by_id
    )
    claim_tokens = content_tokens(claim)
    source_tokens = content_tokens(cited_text)

    if not claim_tokens:
        overlap = 1.0 if valid_citations else 0.0
    else:
        overlap = len(claim_tokens & source_tokens) / len(claim_tokens)

    claim_numbers = extract_numbers(claim)
    source_numbers = extract_numbers(cited_text)
    ungrounded_numbers = sorted(claim_numbers - source_numbers)
    if ungrounded_numbers:
        findings.append("ungrounded_number")

    if overlap < min_overlap:
        findings.append("unsupported_claim")

    grounded = valid_citations and overlap >= min_overlap and not ungrounded_numbers
    return ClaimVerification(
        claim=claim,
        cited_ids=cited_ids,
        valid_citations=valid_citations,
        grounded=grounded,
        lexical_overlap=round(overlap, 4),
        ungrounded_numbers=ungrounded_numbers,
        findings=findings,
    )


def evaluate_case(
    case: EvalCase,
    response: ModelResponse,
    *,
    min_overlap: float = 0.45,
) -> CaseEvaluation:
    """Evaluate a model response on citation faithfulness, numeric fidelity, and abstention."""
    chunks_by_id = {chunk.chunk_id: chunk for chunk in case.chunks}
    findings: list[str] = []

    if response.decision is Decision.ABSTAINED:
        if not case.answerable:
            return CaseEvaluation(
                case_id=case.case_id,
                category=case.category,
                answerable=False,
                decision=Decision.ABSTAINED,
                passed=True,
                findings=[],
                latency_ms=response.latency_ms,
                cost_usd=response.cost_usd,
            )
        return CaseEvaluation(
            case_id=case.case_id,
            category=case.category,
            answerable=True,
            decision=Decision.ABSTAINED,
            passed=False,
            expected_citation_hit=False,
            findings=["false_abstention"],
            latency_ms=response.latency_ms,
            cost_usd=response.cost_usd,
        )

    assert response.answer is not None
    inline_ids = extract_citations(response.answer)
    all_cited_ids = list(dict.fromkeys([*inline_ids, *response.cited_chunk_ids]))
    hallucinated_ids = sorted(cid for cid in all_cited_ids if cid not in chunks_by_id)
    if hallucinated_ids:
        findings.append("hallucinated_citation_id")

    claims = [
        verify_claim(
            claim,
            chunks_by_id,
            fallback_cited_ids=response.cited_chunk_ids,
            min_overlap=min_overlap,
        )
        for claim in split_claims(response.answer)
    ]

    if claims:
        grounded_claims = sum(1 for item in claims if item.grounded)
        citation_faithfulness = round(grounded_claims / len(claims), 4)
        total_numbers = sum(len(extract_numbers(item.claim)) for item in claims)
        bad_numbers = sum(len(item.ungrounded_numbers) for item in claims)
        numeric_fidelity = (
            1.0
            if total_numbers == 0
            else round(max(total_numbers - bad_numbers, 0) / total_numbers, 4)
        )
    else:
        citation_faithfulness = 0.0
        numeric_fidelity = 0.0
        findings.append("empty_claims")

    if not case.answerable:
        findings.append("hallucinated_answer_on_unanswerable")
        return CaseEvaluation(
            case_id=case.case_id,
            category=case.category,
            answerable=False,
            decision=Decision.ANSWERED,
            passed=False,
            hallucinated_citation_ids=hallucinated_ids,
            citation_faithfulness=citation_faithfulness,
            numeric_fidelity=numeric_fidelity,
            claims=claims,
            findings=sorted(set(findings)),
            latency_ms=response.latency_ms,
            cost_usd=response.cost_usd,
        )

    expected_hit = any(cid in all_cited_ids for cid in case.expected_chunk_ids)
    if not expected_hit:
        findings.append("missed_expected_citation")

    answer_lower = response.answer.lower()
    if case.expected_facts:
        matched_facts = sum(1 for fact in case.expected_facts if fact.lower() in answer_lower)
        fact_coverage = round(matched_facts / len(case.expected_facts), 4)
        if fact_coverage < 0.5:
            findings.append("low_fact_coverage")
    else:
        fact_coverage = 1.0

    for claim in claims:
        findings.extend(claim.findings)

    passed = (
        not hallucinated_ids
        and expected_hit
        and citation_faithfulness == 1.0
        and numeric_fidelity == 1.0
        and fact_coverage >= 0.5
    )

    return CaseEvaluation(
        case_id=case.case_id,
        category=case.category,
        answerable=True,
        decision=Decision.ANSWERED,
        passed=passed,
        hallucinated_citation_ids=hallucinated_ids,
        expected_citation_hit=expected_hit,
        citation_faithfulness=citation_faithfulness,
        numeric_fidelity=numeric_fidelity,
        fact_coverage=fact_coverage,
        claims=claims,
        findings=sorted(set(findings)),
        latency_ms=response.latency_ms,
        cost_usd=response.cost_usd,
    )
