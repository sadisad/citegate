"""Unit tests for v0.6.0 bilingual antonym and directional contradiction detection."""

from __future__ import annotations

from citegate.schemas import Decision, DocumentChunk, EvalCase, ModelResponse
from citegate.verifier import (
    _ANTONYM_AXES,
    _normalize_token,
    detect_antonym_contradiction,
    evaluate_case,
    verify_claim,
)


def test_every_antonym_lexicon_token_is_normalized_fixed_point() -> None:
    for axis, pos_words, neg_words in _ANTONYM_AXES:
        for word in pos_words | neg_words:
            assert _normalize_token(word) == word, (
                f"Lexicon token {word!r} in axis {axis!r} normalizes to {_normalize_token(word)!r}"
            )


def _chunk(cid: str, text: str, title: str = "Technical Spec") -> DocumentChunk:
    return DocumentChunk(chunk_id=cid, title=title, text=text)


def test_detects_english_directional_and_policy_antonym_contradictions() -> None:
    pairs = [
        (
            "CPU P95 inference latency decreased by 53% after switching to ONNX Runtime.",
            "CPU P95 inference latency increased by 53% after switching to ONNX Runtime [c1].",
        ),
        (
            "Setting LEAFSENTRY_PRELOAD_MODEL=1 is optional for local development.",
            "Setting LEAFSENTRY_PRELOAD_MODEL=1 is mandatory for local development [c1].",
        ),
        (
            "The CI release gate allows offline JSONL trace replay in pull requests.",
            "The CI release gate blocks offline JSONL trace replay in pull requests [c1].",
        ),
        (
            "Paddy v2 accepted accuracy passed all four ADR-0001 release gates.",
            "Paddy v2 accepted accuracy failed all four ADR-0001 release gates [c1].",
        ),
        (
            "Elevation above 2600 meters triggers the extreme elevation abstention policy.",
            "Elevation below 2600 meters triggers the extreme elevation abstention policy [c1].",
        ),
        (
            "Before inference runs, the quality gate checks image brightness and sharpness.",
            "After inference runs, the quality gate checks image brightness and sharpness [c1].",
        ),
        (
            "The audit report includes per-class recall metrics for every paddy class.",
            "The audit report excludes per-class recall metrics for every paddy class [c1].",
        ),
        (
            "Verified clean water irrigation is safe for young rice seedlings.",
            "Verified clean water irrigation is toxic for young rice seedlings [c1].",
        ),
        (
            "The evaluation repository is public under the Apache license.",
            "The evaluation repository is private under the Apache license [c1].",
        ),
    ]
    for source_text, contradicted_claim in pairs:
        chunk = _chunk("c1", source_text)
        assert detect_antonym_contradiction(contradicted_claim, [chunk]) is True, (
            f"Expected contradiction for claim={contradicted_claim!r}"
        )


def test_detects_indonesian_directional_and_policy_antonym_contradictions() -> None:
    pairs = [
        (
            "Akurasi selektif model padi meningkat tajam pada foto lapangan Bangladesh.",
            "Akurasi selektif model padi menurun tajam pada foto lapangan Bangladesh [id1].",
        ),
        (
            "Validasi lapangan Indonesia wajib dijalankan sebelum klaim diagnostik dirilis.",
            "Validasi lapangan Indonesia opsional dijalankan sebelum klaim diagnostik "
            "dirilis [id1].",
        ),
        (
            "Kandidat rilis lulus seluruh gerbang penerimaan ADR-0001 pada pengujian.",
            "Kandidat rilis gagal seluruh gerbang penerimaan ADR-0001 pada pengujian [id1].",
        ),
        (
            "Pemeriksaan kualitas gambar dijalankan sebelum inferensi model dimulai.",
            "Pemeriksaan kualitas gambar dijalankan setelah inferensi model dimulai [id1].",
        ),
        (
            "Pestisida organik terverifikasi aman bagi bibit padi muda di sawah.",
            "Pestisida organik terverifikasi berbahaya bagi bibit padi muda di sawah [id1].",
        ),
    ]
    for source_text, contradicted_claim in pairs:
        chunk = _chunk("id1", source_text)
        assert detect_antonym_contradiction(contradicted_claim, [chunk]) is True, (
            f"Expected Indonesian contradiction for claim={contradicted_claim!r}"
        )


def test_no_false_positives_on_contrast_ranges_double_inversion_and_temporal_sequence() -> None:
    # 1. Contrast sentence: opposite directions on DIFFERENT metrics in separate clauses
    contrast = _chunk(
        "c-contrast",
        "Under domain shift, accepted coverage decreased to 35.6%, "
        "whereas selective accuracy increased to 92.9%.",
    )
    assert (
        detect_antonym_contradiction(
            "Under domain shift, selective accuracy increased to 92.9% [c-contrast].",
            [contrast],
        )
        is False
    )
    assert (
        detect_antonym_contradiction(
            "Under domain shift, accepted coverage decreased to 35.6% [c-contrast].",
            [contrast],
        )
        is False
    )
    # Flipping one of the two contrast clauses IS caught
    assert (
        detect_antonym_contradiction(
            "Under domain shift, selective accuracy decreased to 92.9% [c-contrast].",
            [contrast],
        )
        is True
    )

    # 2. Neutral range mentioning both sides in one clause -> not a directional contradiction
    range_chunk = _chunk(
        "c-range",
        "The threshold sweep explores minimum and maximum confidence cutoffs across splits.",
    )
    assert (
        detect_antonym_contradiction(
            "The threshold sweep explores maximum confidence cutoffs across splits [c-range].",
            [range_chunk],
        )
        is False
    )

    # 3. Double inversion (opposite negation + opposite antonym) -> not antonym_contradiction
    dec_chunk = _chunk(
        "c-dec",
        "P95 inference latency decreased after ONNX quantization.",
    )
    assert (
        detect_antonym_contradiction(
            "P95 inference latency did not increase after ONNX quantization [c-dec].",
            [dec_chunk],
        )
        is False
    )

    # 4. Temporal sequence regression from live DeepSeek replay (hop-01):
    # A -> X -> B means 'X after A' and 'X before B' are both true simultaneously.
    hop_chunk = _chunk(
        "hop-1a",
        "Setting LEAFSENTRY_PRELOAD_MODEL=1 loads weights during startup so "
        "/health/ready reports 200 before traffic reaches the container.",
    )
    assert (
        detect_antonym_contradiction(
            "LEAFSENTRY_PRELOAD_MODEL=1 loads weights at startup; "
            "/health/ready reports 200 only after preload [hop-1a].",
            [hop_chunk],
        )
        is False
    )
    # Flipping the SAME landmark ('traffic') IS caught
    assert (
        detect_antonym_contradiction(
            "/health/ready reports 200 after traffic reaches the container [hop-1a].",
            [hop_chunk],
        )
        is True
    )


def test_verify_claim_and_evaluate_case_flag_antonym_contradiction() -> None:
    chunk = _chunk(
        "m-1",
        "Paddy v2 reduced Bangladesh accepted error rate from 21.15% to 7.14%.",
    )
    res = verify_claim(
        "Paddy v2 increased Bangladesh accepted error rate from 21.15% to 7.14% [m-1].",
        {"m-1": chunk},
        fallback_cited_ids=[],
    )
    assert res.grounded is False
    assert "antonym_contradiction" in res.findings
    assert "negation_mismatch" not in res.findings

    case = EvalCase(
        case_id="ant-01",
        category="factual",
        question="What happened to the Bangladesh accepted error rate in Paddy v2?",
        answerable=True,
        expected_chunk_ids=["m-1"],
        expected_facts=["7.14%"],
        chunks=[chunk],
    )
    bad = ModelResponse(
        decision=Decision.ANSWERED,
        answer="Paddy v2 increased Bangladesh accepted error rate from 21.15% to 7.14% [m-1].",
        cited_chunk_ids=["m-1"],
        latency_ms=10.0,
    )
    ev_bad = evaluate_case(case, bad)
    assert ev_bad.passed is False
    assert ev_bad.citation_faithfulness == 0.0
    assert "antonym_contradiction" in ev_bad.findings

    good = ModelResponse(
        decision=Decision.ANSWERED,
        answer="Paddy v2 reduced Bangladesh accepted error rate from 21.15% to 7.14% [m-1].",
        cited_chunk_ids=["m-1"],
        latency_ms=10.0,
    )
    ev_good = evaluate_case(case, good)
    assert ev_good.passed is True
    assert ev_good.citation_faithfulness == 1.0
    assert "antonym_contradiction" not in ev_good.findings
