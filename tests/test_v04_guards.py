"""Unit tests for v0.4.0 bilingual number/unit normalization and negation-flip guards."""

from __future__ import annotations

from citegate.schemas import Decision, DocumentChunk, EvalCase, ModelResponse
from citegate.verifier import (
    detect_negation_flip,
    evaluate_case,
    extract_numbers,
    has_negation,
    verify_claim,
)


def _chunk(cid: str, text: str, title: str = "Agronomy Reference") -> DocumentChunk:
    return DocumentChunk(chunk_id=cid, title=title, text=text)


def test_extract_numbers_handles_attached_si_units_and_ranges() -> None:
    nums = extract_numbers("Elevation 600-1500m, rainfall 100mm, latency 33.6ms, dose 2.5kg.")
    assert nums == {"600", "1500", "100", "33.6", "2.5"}


def test_extract_numbers_handles_indonesian_and_english_separators() -> None:
    assert extract_numbers("Curah hujan 1.500.000 ml, nilai 0,75 dan 78,85% serta 1.234,56") == {
        "1500000",
        "0.75",
        "78.85%",
        "1234.56",
    }
    assert extract_numbers("Budget 1,234.56 USD with 0.20 margin and 100.0 score") == {
        "1234.56",
        "0.2",
        "100",
    }


def test_bilingual_numeric_grounding_accepts_format_equivalents_and_catches_hallucinations() -> (
    None
):
    chunks = {
        "agri-1": _chunk(
            "agri-1",
            "Arabica coffee grows best at 1000 to 1500 m elevation with 0.75 minimum confidence.",
        )
    }

    # Indonesian thousands (1.500m) + decimal comma (0,75) + attached unit (1000m) should pass.
    ok_claim = verify_claim(
        "Arabica coffee grows best at 1000m to 1.500m elevation with 0,75 confidence [agri-1].",
        chunks,
        fallback_cited_ids=[],
    )
    assert ok_claim.grounded is True
    assert ok_claim.ungrounded_numbers == []

    # Hallucinated attached unit (2500m) must be caught instead of silently skipped.
    bad_claim = verify_claim(
        "Arabica coffee grows best at 1000m to 2500m elevation with 0,75 confidence [agri-1].",
        chunks,
        fallback_cited_ids=[],
    )
    assert bad_claim.grounded is False
    assert "ungrounded_number" in bad_claim.findings
    assert "2500" in bad_claim.ungrounded_numbers

    # Hallucinated Indonesian thousands (2.500m) must also be caught.
    bad_id_claim = verify_claim(
        "Arabica coffee grows best at 1.000m to 2.500m elevation with 0,75 confidence [agri-1].",
        chunks,
        fallback_cited_ids=[],
    )
    assert bad_id_claim.grounded is False
    assert "ungrounded_number" in bad_id_claim.findings


def test_negation_flip_catches_english_and_indonesian_polarity_inversions() -> None:
    en_chunk = _chunk(
        "policy-1",
        "LeafSentry does not prescribe pesticide dosages for any crop.",
    )
    id_chunk = _chunk(
        "policy-2",
        "Permintaan di luar batas Indonesia tidak memanggil Open-Meteo.",
    )
    pos_chunk = _chunk(
        "policy-3",
        "Common bean visual triage is supported by LeafSentry production.",
    )

    assert has_negation("LeafSentry doesn't prescribe pesticide dosages.") is True
    assert has_negation("Permintaan tidak memanggil Open-Meteo.") is True
    assert has_negation("LeafSentry prescribes pesticide dosages.") is False

    # Negated source -> affirmative hallucination (EN & ID)
    assert (
        detect_negation_flip(
            "LeafSentry prescribes pesticide dosages for any crop [policy-1].",
            [en_chunk],
        )
        is True
    )
    assert (
        detect_negation_flip(
            "Permintaan di luar batas Indonesia memanggil Open-Meteo [policy-2].",
            [id_chunk],
        )
        is True
    )

    # Affirmative source -> negated hallucination (EN)
    assert (
        detect_negation_flip(
            "Common bean visual triage is not supported by LeafSentry production [policy-3].",
            [pos_chunk],
        )
        is True
    )


def test_negation_flip_respects_contrast_clauses_without_false_positives() -> None:
    chunk = _chunk(
        "contrast-1",
        "Common bean visual triage is supported in production, "
        "whereas wheat triage is not supported.",
    )
    # Claim faithfully reflects the affirmative clause
    assert (
        detect_negation_flip(
            "Common bean visual triage is supported in production [contrast-1].",
            [chunk],
        )
        is False
    )
    # Claim faithfully reflects the negated clause
    assert (
        detect_negation_flip(
            "Wheat triage is not supported [contrast-1].",
            [chunk],
        )
        is False
    )
    # Claim flips the affirmative clause to negated -> caught
    assert (
        detect_negation_flip(
            "Common bean visual triage is not supported in production [contrast-1].",
            [chunk],
        )
        is True
    )
    # Verbatim multi-clause sentence with semicolon + negation -> never a false positive
    id_multi = _chunk(
        "kentang-note",
        "Kentang cocok pada ketinggian 900 hingga 2000 meter dengan drainase baik; "
        "sistem tidak menghitung estimasi tonase hasil panen per hektar.",
    )
    assert (
        detect_negation_flip(
            "Kentang cocok pada ketinggian 900 hingga 2000 meter dengan drainase baik; "
            "sistem tidak menghitung estimasi tonase hasil panen per hektar [kentang-note].",
            [id_multi],
        )
        is False
    )
    # Prepositional 'tanpa' tail & purpose 'so ... cannot' clause (regression from live LLM replay)
    agri_bounds = _chunk(
        "bounds-policy",
        "Permintaan di luar batas koordinat Indonesia langsung mengembalikan decision abstained "
        "dengan alasan out_of_coverage_region tanpa memanggil Open-Meteo, sedangkan elevasi "
        "di atas 2600 meter mengembalikan alasan extreme_elevation.",
    )
    assert (
        detect_negation_flip(
            "Luar Indonesia: decision abstained, alasan out_of_coverage_region, "
            "tanpa panggil Open-Meteo [bounds-policy].",
            [agri_bounds],
        )
        is False
    )
    assert (
        detect_negation_flip(
            "Luar Indonesia: decision abstained, memanggil Open-Meteo [bounds-policy].",
            [agri_bounds],
        )
        is True
    )
    hop_purpose = _chunk(
        "hop-2a",
        "Model loading pins a 40-character Hugging Face commit revision with HF_HUB_OFFLINE=1 "
        "so weights cannot drift across deploys.",
    )
    assert (
        detect_negation_flip(
            "Hugging Face commit pinned, HF_HUB_OFFLINE=1 set [hop-2a].",
            [hop_purpose],
        )
        is False
    )
    assert (
        detect_negation_flip(
            "Weights can drift across deploys [hop-2a].",
            [hop_purpose],
        )
        is True
    )


def test_evaluate_case_fails_on_negation_mismatch_even_with_perfect_lexical_overlap() -> None:
    case = EvalCase(
        case_id="neg-01",
        category="factual",
        question="Does LeafSentry prescribe pesticide dosages?",
        answerable=True,
        expected_chunk_ids=["policy-1"],
        expected_facts=["pesticide"],
        chunks=[
            _chunk(
                "policy-1",
                "LeafSentry does not prescribe pesticide dosages for farmers.",
            )
        ],
    )
    flipped_response = ModelResponse(
        decision=Decision.ANSWERED,
        answer="LeafSentry prescribes pesticide dosages for farmers [policy-1].",
        cited_chunk_ids=["policy-1"],
        latency_ms=12.0,
    )
    ev = evaluate_case(case, flipped_response)
    assert ev.passed is False
    assert ev.citation_faithfulness == 0.0
    assert "negation_mismatch" in ev.findings

    faithful_response = ModelResponse(
        decision=Decision.ANSWERED,
        answer="LeafSentry does not prescribe pesticide dosages for farmers [policy-1].",
        cited_chunk_ids=["policy-1"],
        latency_ms=12.0,
    )
    ok_ev = evaluate_case(case, faithful_response)
    assert ok_ev.passed is True
    assert ok_ev.citation_faithfulness == 1.0
    assert "negation_mismatch" not in ok_ev.findings
