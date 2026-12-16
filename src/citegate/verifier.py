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
_CLAUSE_SPLIT = re.compile(
    r"[,;:]|\b(?:whereas|while|but|however|so(?:\s+that)?|sedangkan|namun|tetapi|sehingga|agar)\b|(?=\b(?:without|tanpa)\b)",
    re.IGNORECASE,
)
_WORD_PATTERN = re.compile(r"[a-z0-9]+")
_UNIT_SUFFIXES = "mdpl|usd|idr|mm|cm|km|mg|kg|ml|ms|hr|gb|mb|kb|tb|rp|°c|c|f|m|g|l|s|h|d"
_NUMBER_PATTERN = re.compile(
    rf"(?<![A-Za-z0-9_])"
    rf"(\d+(?:[.,]\d{{3}})*(?:[.,]\d+)?%?)"
    rf"(?:(?:{_UNIT_SUFFIXES})(?![A-Za-z0-9_])|(?![A-Za-z0-9_]))",
    re.IGNORECASE,
)
_SINGLE_DOT_THOUSANDS = re.compile(r"^[1-9]\d{0,2}\.\d{3}$")
_MULTI_DOT_THOUSANDS = re.compile(r"^\d{1,3}(?:\.\d{3}){2,}$")
_COMMA_THOUSANDS = re.compile(r"^\d{1,3}(?:,\d{3})+$")

_NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        # English negation & prohibition cues (contractions normalized before matching)
        "not",
        "no",
        "never",
        "none",
        "neither",
        "nor",
        "without",
        "cannot",
        "cant",
        "dont",
        "doesnt",
        "didnt",
        "isnt",
        "arent",
        "wasnt",
        "werent",
        "wont",
        "wouldnt",
        "shouldnt",
        "couldnt",
        "mustnt",
        "hasnt",
        "havent",
        "hadnt",
        "prohibited",
        "forbidden",
        "unsupported",
        "disabled",
        # Indonesian negation & prohibition cues
        "tidak",
        "tak",
        "bukan",
        "belum",
        "jangan",
        "tanpa",
        "dilarang",
        "mustahil",
    }
)

# High-precision bilingual (English + Indonesian) directional and binary antonym axes.
# Tokens are pre-normalized via _normalize_token rules (regular trailing 's' stripped).
_ANTONYM_AXES: tuple[tuple[str, frozenset[str], frozenset[str]], ...] = (
    (
        "direction",
        frozenset(
            {
                "increase",
                "increased",
                "increasing",
                "rise",
                "rose",
                "risen",
                "rising",
                "higher",
                "grow",
                "grew",
                "grown",
                "growing",
                "growth",
                "expand",
                "expanded",
                "expanding",
                "gain",
                "gained",
                "naik",
                "meningkat",
                "peningkatan",
                "bertambah",
            }
        ),
        frozenset(
            {
                "decrease",
                "decreased",
                "decreasing",
                "fall",
                "fell",
                "fallen",
                "falling",
                "lower",
                "shrink",
                "shrank",
                "shrinking",
                "drop",
                "dropped",
                "dropping",
                "decline",
                "declined",
                "declining",
                "reduce",
                "reduced",
                "reducing",
                "reduction",
                "turun",
                "menurun",
                "penurunan",
                "berkurang",
            }
        ),
    ),
    (
        "permission",
        frozenset(
            {
                "allow",
                "allowed",
                "allowing",
                "permit",
                "permitted",
                "permitting",
                "enable",
                "enabled",
                "enabling",
                "approve",
                "approved",
                "approving",
                "boleh",
                "diperbolehkan",
                "diizinkan",
                "mengizinkan",
                "aktif",
                "diaktifkan",
            }
        ),
        frozenset(
            {
                "forbid",
                "forbidden",
                "forbidding",
                "prohibit",
                "prohibited",
                "prohibiting",
                "ban",
                "banned",
                "banning",
                "disable",
                "disabled",
                "disabling",
                "deny",
                "denied",
                "denying",
                "block",
                "blocked",
                "blocking",
                "disallow",
                "disallowed",
                "dilarang",
                "melarang",
                "dinonaktifkan",
                "nonaktif",
            }
        ),
    ),
    (
        "obligation",
        frozenset(
            {"require", "required", "requiring", "mandatory", "compulsory", "wajib", "diwajibkan"}
        ),
        frozenset({"optional", "voluntary", "opsional", "sukarela"}),
    ),
    (
        "pass_fail",
        frozenset(
            {
                "pass",
                "passed",
                "passing",
                "succeed",
                "succeeded",
                "succeeding",
                "success",
                "successful",
                "lulus",
                "berhasil",
            }
        ),
        frozenset(
            {
                "fail",
                "failed",
                "failing",
                "failure",
                "gagal",
            }
        ),
    ),
    (
        "acceptance",
        frozenset({"accept", "accepted", "accepting", "diterima"}),
        frozenset(
            {
                "reject",
                "rejected",
                "rejecting",
                "abstain",
                "abstained",
                "abstaining",
                "refuse",
                "refused",
                "refusing",
                "ditolak",
            }
        ),
    ),
    (
        "comparison",
        frozenset(
            {
                "above",
                "exceed",
                "exceeded",
                "exceeding",
                "greater",
                "maximum",
                "maksimum",
                "maksimal",
                "tertinggi",
                "melebihi",
            }
        ),
        frozenset(
            {
                "below",
                "minimum",
                "minimal",
                "terendah",
            }
        ),
    ),
    (
        "temporal",
        frozenset({"before", "prior", "earlier", "sebelum", "sebelumnya"}),
        frozenset({"after", "later", "sesudah", "setelah", "setelahnya"}),
    ),
    (
        "inclusion",
        frozenset(
            {
                "include",
                "included",
                "including",
                "contain",
                "contained",
                "containing",
                "mencakup",
                "termasuk",
            }
        ),
        frozenset(
            {
                "exclude",
                "excluded",
                "excluding",
                "omit",
                "omitted",
                "omitting",
                "mengecualikan",
                "kecuali",
            }
        ),
    ),
    (
        "safety",
        frozenset({"safe", "safely", "benign", "harmless", "aman", "sehat"}),
        frozenset({"unsafe", "dangerous", "harmful", "toxic", "hazardous", "berbahaya", "beracun"}),
    ),
    (
        "state",
        frozenset({"true", "valid", "public", "online", "benar", "publik"}),
        frozenset({"false", "invalid", "private", "offline", "salah", "privat"}),
    ),
)

_ANTONYM_TOKEN_TO_AXIS: dict[str, tuple[str, int]] = {}
for _axis_name, _pos_words, _neg_words in _ANTONYM_AXES:
    for _w in _pos_words:
        _ANTONYM_TOKEN_TO_AXIS[_w] = (_axis_name, 1)
    for _w in _neg_words:
        _ANTONYM_TOKEN_TO_AXIS[_w] = (_axis_name, -1)

_ALL_ANTONYM_TOKENS: frozenset[str] = frozenset(_ANTONYM_TOKEN_TO_AXIS.keys())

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
        "harus",
        "kasus",
        "khusus",
        "lulus",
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
        and not token.endswith(("ss", "is", "ous"))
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


def _normalize_contractions(text: str) -> str:
    """Fold English apostrophe contractions (e.g., don't -> dont, can't -> cant)."""
    normalized = text.replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\b([A-Za-z]+)'(t|nt)\b", r"\1\2", normalized, flags=re.IGNORECASE)


def _strip_trailing_decimal_zeros(num: str) -> str:
    """Normalize decimal zeros (e.g. 0.20 -> 0.2, 100.0 -> 100)."""
    if "." not in num:
        return num
    stripped = num.rstrip("0").rstrip(".")
    return stripped or "0"


def _canonical_number_variants(raw: str) -> tuple[str, set[str]]:
    """Canonicalize an EN/ID number token and return (primary, accepted_variants).

    Handles:
    - English thousands & decimals: ``1,500`` -> ``1500``, ``1,234.56`` -> ``1234.56``
    - Indonesian thousands & decimals: ``1.500.000`` -> ``1500000``, ``1.234,56`` -> ``1234.56``,
      ``0,75`` -> ``0.75``, ``78,85%`` -> ``78.85%``
    - Ambiguous single-dot 3-digit group (``1.500``): primary ``1.5``, variants ``{"1.5", "1500"}``
      so Indonesian ``1.500`` matches ``1500`` while English ``1.500`` still matches ``1.5``.
    """
    is_percent = raw.endswith("%")
    body = raw[:-1] if is_percent else raw
    suffix = "%" if is_percent else ""

    if "," in body and "." in body:
        if body.rfind(".") > body.rfind(","):
            canonical = _strip_trailing_decimal_zeros(body.replace(",", ""))
        else:
            canonical = _strip_trailing_decimal_zeros(body.replace(".", "").replace(",", "."))
        token = f"{canonical}{suffix}"
        return token, {token}

    if "," in body:
        if _COMMA_THOUSANDS.match(body):
            canonical = body.replace(",", "")
        else:
            canonical = _strip_trailing_decimal_zeros(body.replace(",", "."))
        token = f"{canonical}{suffix}"
        return token, {token}

    if "." in body:
        if _MULTI_DOT_THOUSANDS.match(body):
            token = f"{body.replace('.', '')}{suffix}"
            return token, {token}
        if _SINGLE_DOT_THOUSANDS.match(body):
            decimal_form = f"{_strip_trailing_decimal_zeros(body)}{suffix}"
            thousands_form = f"{body.replace('.', '')}{suffix}"
            return decimal_form, {decimal_form, thousands_form}
        token = f"{_strip_trailing_decimal_zeros(body)}{suffix}"
        return token, {token}

    token = f"{body}{suffix}"
    return token, {token}


def extract_numbers(text: str) -> set[str]:
    """Extract canonicalized numeric tokens (handling EN/ID separators and attached SI units)."""
    cleaned = _CITATION_PATTERN.sub(" ", text)
    return {
        _canonical_number_variants(match.group(1))[0] for match in _NUMBER_PATTERN.finditer(cleaned)
    }


def _extract_number_entries(text: str) -> list[tuple[str, set[str]]]:
    """Extract (primary, variant_set) tuples for bilingual numeric grounding."""
    cleaned = _CITATION_PATTERN.sub(" ", text)
    return [
        _canonical_number_variants(match.group(1)) for match in _NUMBER_PATTERN.finditer(cleaned)
    ]


def has_negation(text: str) -> bool:
    """Return True if text contains an explicit English or Indonesian negation cue."""
    cleaned = _normalize_contractions(_CITATION_PATTERN.sub(" ", text)).lower()
    tokens = _WORD_PATTERN.findall(cleaned)
    return any(tok in _NEGATION_TOKENS for tok in tokens)


def _topic_tokens(text: str) -> set[str]:
    """Extract content tokens excluding negation cues so polarity doesn't skew alignment."""
    cleaned = _normalize_contractions(_CITATION_PATTERN.sub(" ", text)).lower()
    return {
        _normalize_token(tok)
        for tok in _WORD_PATTERN.findall(cleaned)
        if len(tok) > 1 and tok not in _STOPWORDS and tok not in _NEGATION_TOKENS
    }


def detect_negation_flip(
    claim: str,
    cited_chunks: list[DocumentChunk],
    *,
    min_topic_overlap: float = 0.45,
) -> bool:
    """Detect deterministic polarity flips between a claim and its aligned cited sentence/clause.

    To avoid false positives on multi-clause or contrast sentences ("A is X, whereas B is not Y"),
    the detector splits both the claim and cited sentences into clauses and checks polarity per
    aligned clause, flagging a mismatch only when topic alignment is strong (>= min_topic_overlap
    and >= 2 shared non-negation content tokens) and no equally strong source clause matches the
    claim clause's polarity.
    """
    if not cited_chunks:
        return False

    source_sentences: list[str] = []
    source_clauses: list[str] = []
    for chunk in cited_chunks:
        for sentence in split_claims(chunk.text):
            source_sentences.append(sentence)
            clauses = [seg.strip() for seg in _CLAUSE_SPLIT.split(sentence) if seg.strip()]
            source_clauses.extend(clauses)

    if not source_sentences:
        return False

    claim_clauses = [seg.strip() for seg in _CLAUSE_SPLIT.split(claim) if seg.strip()]
    if not claim_clauses:
        claim_clauses = [claim]

    for sub_claim in claim_clauses:
        claim_topic = _topic_tokens(sub_claim)
        if len(claim_topic) < 2:
            continue
        claim_neg = has_negation(sub_claim)

        best_sent_overlap = 0.0
        best_sent_shared = 0
        best_sent_neg: bool | None = None
        for sent in source_sentences:
            sent_topic = _topic_tokens(sent)
            shared = len(claim_topic & sent_topic)
            overlap = shared / len(claim_topic)
            if overlap > best_sent_overlap or (
                overlap == best_sent_overlap and shared > best_sent_shared
            ):
                best_sent_overlap = overlap
                best_sent_shared = shared
                best_sent_neg = has_negation(sent)

        if best_sent_overlap < min_topic_overlap or best_sent_shared < 2:
            continue

        best_matching_clause_overlap = 0.0
        best_opposite_clause_overlap = 0.0
        for clause in source_clauses:
            clause_topic = _topic_tokens(clause)
            shared = len(claim_topic & clause_topic)
            if shared < 2:
                continue
            overlap = shared / len(claim_topic)
            if has_negation(clause) == claim_neg:
                best_matching_clause_overlap = max(best_matching_clause_overlap, overlap)
            else:
                best_opposite_clause_overlap = max(best_opposite_clause_overlap, overlap)

        # If a specific source clause aligns strongly AND matches polarity, no flip.
        if best_matching_clause_overlap >= min_topic_overlap and (
            best_matching_clause_overlap >= best_opposite_clause_overlap - 0.05
        ):
            continue

        if best_opposite_clause_overlap >= min_topic_overlap and (
            best_opposite_clause_overlap > best_matching_clause_overlap
        ):
            return True

        if best_sent_neg is not None and claim_neg != best_sent_neg:
            return True

    return False


def _extract_antonym_axes(text: str) -> dict[str, int]:
    """Return active unambiguous antonym axes (+1 or -1) present in text.

    If a clause contains tokens from both sides of the same axis (e.g., a range
    or dual-sided comparison like 'low to high' or 'increase or decrease'), that
    axis is omitted so neutral range descriptions never trigger false positives.
    """
    cleaned = _normalize_contractions(_CITATION_PATTERN.sub(" ", text)).lower()
    seen_sides: dict[str, set[int]] = {}
    for raw_tok in _WORD_PATTERN.findall(cleaned):
        tok = _normalize_token(raw_tok)
        entry = _ANTONYM_TOKEN_TO_AXIS.get(tok)
        if entry is None:
            continue
        axis, side = entry
        seen_sides.setdefault(axis, set()).add(side)
    return {axis: next(iter(sides)) for axis, sides in seen_sides.items() if len(sides) == 1}


def _antonym_topic_tokens(text: str) -> set[str]:
    """Extract topic tokens excluding negation and antonym cues for stable clause alignment."""
    cleaned = _normalize_contractions(_CITATION_PATTERN.sub(" ", text)).lower()
    return {
        tok
        for raw_tok in _WORD_PATTERN.findall(cleaned)
        if len(raw_tok) > 1
        and raw_tok not in _STOPWORDS
        and raw_tok not in _NEGATION_TOKENS
        and (tok := _normalize_token(raw_tok)) not in _ALL_ANTONYM_TOKENS
    }


_TEMPORAL_MARKERS: frozenset[str] = frozenset(
    {"before", "prior", "after", "sebelum", "sesudah", "setelah"}
)


def _temporal_object_tokens(text: str) -> set[str]:
    """Extract normalized content tokens immediately following a temporal preposition.

    In a sequence A -> X -> B, 'X happens after A' and 'X happens before B' are both
    true. Requiring the post-preposition object to overlap prevents false positives
    across different timeline landmarks while still catching direct inversions such
    as 'before inference' vs 'after inference'.
    """
    cleaned = _normalize_contractions(_CITATION_PATTERN.sub(" ", text)).lower()
    raw_tokens = _WORD_PATTERN.findall(cleaned)
    objects: set[str] = set()
    for idx, raw_tok in enumerate(raw_tokens):
        if raw_tok not in _TEMPORAL_MARKERS:
            continue
        collected = 0
        for nxt in raw_tokens[idx + 1 : idx + 5]:
            if nxt in _STOPWORDS or len(nxt) <= 1:
                continue
            objects.add(_normalize_token(nxt))
            collected += 1
            if collected >= 2:
                break
    return objects


def detect_antonym_contradiction(
    claim: str,
    cited_chunks: list[DocumentChunk],
    *,
    min_topic_overlap: float = 0.45,
) -> bool:
    """Detect clause-level bilingual (EN/ID) antonym and directional contradictions.

    Flags a claim clause when it aligns strongly on non-antonym topic tokens
    (>= min_topic_overlap and >= 2 shared topic tokens) with a cited source
    clause/sentence of the SAME negation polarity that asserts the opposite side
    of an unambiguous antonym axis (e.g., increase vs decrease, allow vs deny,
    required vs optional, before vs after on the same event, naik vs turun,
    wajib vs opsional), and no equally strong aligned source clause matches the
    claim's side.
    """
    if not cited_chunks:
        return False

    source_units: list[tuple[set[str], dict[str, int], bool, set[str]]] = []
    for chunk in cited_chunks:
        for sentence in split_claims(chunk.text):
            clauses = [seg.strip() for seg in _CLAUSE_SPLIT.split(sentence) if seg.strip()]
            units = clauses if clauses else [sentence]
            for unit in units:
                axes = _extract_antonym_axes(unit)
                if axes:
                    source_units.append(
                        (
                            _antonym_topic_tokens(unit),
                            axes,
                            has_negation(unit),
                            _temporal_object_tokens(unit),
                        )
                    )

    if not source_units:
        return False

    claim_clauses = [seg.strip() for seg in _CLAUSE_SPLIT.split(claim) if seg.strip()]
    if not claim_clauses:
        claim_clauses = [claim]

    for sub_claim in claim_clauses:
        claim_axes = _extract_antonym_axes(sub_claim)
        if not claim_axes:
            continue
        claim_topic = _antonym_topic_tokens(sub_claim)
        if len(claim_topic) < 2:
            continue
        claim_neg = has_negation(sub_claim)
        claim_temp_objs = _temporal_object_tokens(sub_claim)

        for axis, claim_side in claim_axes.items():
            best_same = 0.0
            best_opposite = 0.0
            for src_topic, src_axes, src_neg, src_temp_objs in source_units:
                if src_neg != claim_neg:
                    continue
                src_side = src_axes.get(axis)
                if src_side is None:
                    continue
                shared = len(claim_topic & src_topic)
                if shared < 2:
                    continue
                if (
                    axis == "temporal"
                    and src_side != claim_side
                    and not (
                        claim_temp_objs and src_temp_objs and (claim_temp_objs & src_temp_objs)
                    )
                ):
                    continue
                overlap = shared / len(claim_topic)
                if src_side == claim_side:
                    best_same = max(best_same, overlap)
                else:
                    best_opposite = max(best_opposite, overlap)

            if best_same >= min_topic_overlap and best_same >= best_opposite - 0.05:
                continue
            if best_opposite >= min_topic_overlap and best_opposite > best_same:
                return True

    return False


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

    cited_chunks = [chunks_by_id[cid] for cid in cited_ids if cid in chunks_by_id]
    cited_text = " ".join(f"{chunk.title} {chunk.text}" for chunk in cited_chunks)
    claim_tokens = content_tokens(claim)
    source_tokens = content_tokens(cited_text)

    if not claim_tokens:
        overlap = 1.0 if valid_citations else 0.0
    else:
        overlap = len(claim_tokens & source_tokens) / len(claim_tokens)

    claim_number_entries = _extract_number_entries(claim)
    source_number_variants: set[str] = set()
    for _, variants in _extract_number_entries(cited_text):
        source_number_variants.update(variants)
    ungrounded_numbers = sorted(
        {
            primary
            for primary, variants in claim_number_entries
            if not (variants & source_number_variants)
        }
    )
    if ungrounded_numbers:
        findings.append("ungrounded_number")

    if overlap < min_overlap:
        findings.append("unsupported_claim")

    negation_flipped = valid_citations and detect_negation_flip(
        claim,
        cited_chunks,
        min_topic_overlap=min_overlap,
    )
    if negation_flipped:
        findings.append("negation_mismatch")

    antonym_flipped = (
        valid_citations
        and not negation_flipped
        and detect_antonym_contradiction(
            claim,
            cited_chunks,
            min_topic_overlap=min_overlap,
        )
    )
    if antonym_flipped:
        findings.append("antonym_contradiction")

    grounded = (
        valid_citations
        and overlap >= min_overlap
        and not ungrounded_numbers
        and not negation_flipped
        and not antonym_flipped
    )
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
