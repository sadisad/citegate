from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from citegate.cli import main
from citegate.evaluator import (
    evaluate_gates,
    load_dataset,
    nearest_rank_percentile,
    render_comparison_markdown,
    run_benchmark,
)
from citegate.providers import GroundedExtractiveProvider, NaiveAlwaysAnswerProvider
from citegate.schemas import Decision, DocumentChunk, EvalCase, GatePolicy, ModelResponse
from citegate.verifier import evaluate_case, extract_citations, extract_numbers, verify_claim

DATASET_PATH = Path(__file__).resolve().parent.parent / "datasets" / "core_v1.json"


def _sample_case(answerable: bool = True) -> EvalCase:
    return EvalCase(
        case_id="sample-1",
        category="numeric" if answerable else "unanswerable",
        question="What top-1 accuracy did LeafSentry achieve on 128 test images?",
        answerable=answerable,
        expected_chunk_ids=["c1"] if answerable else [],
        expected_facts=["96.875%", "128"] if answerable else [],
        chunks=[
            DocumentChunk(
                chunk_id="c1",
                title="Evaluation report",
                text="LeafSentry achieved 96.875% top-1 accuracy on 128 pinned test images.",
            ),
            DocumentChunk(
                chunk_id="c2",
                title="License",
                text="The project is licensed under Apache-2.0.",
            ),
        ],
    )


def test_extract_citations_and_numbers() -> None:
    text = "Accuracy reached 96.875% on 1,280 images [c1] and 200ms latency [c2] [c1]."
    assert extract_citations(text) == ["c1", "c2"]
    assert extract_numbers(text) == {"96.875%", "1280", "200"}


def test_verify_claim_catches_ungrounded_numbers_and_hallucinated_ids() -> None:
    case = _sample_case()
    chunks_by_id = {chunk.chunk_id: chunk for chunk in case.chunks}

    ok = verify_claim(
        "LeafSentry achieved 96.875% top-1 accuracy on 128 pinned test images [c1].",
        chunks_by_id,
        fallback_cited_ids=[],
    )
    assert ok.grounded is True
    assert ok.findings == []

    bad_num = verify_claim(
        "LeafSentry achieved 99.5% top-1 accuracy on 128 pinned test images [c1].",
        chunks_by_id,
        fallback_cited_ids=[],
    )
    assert bad_num.grounded is False
    assert "ungrounded_number" in bad_num.findings
    assert bad_num.ungrounded_numbers == ["99.5%"]

    bad_id = verify_claim(
        "LeafSentry achieved 96.875% accuracy [ghost-99].",
        chunks_by_id,
        fallback_cited_ids=[],
    )
    assert bad_id.valid_citations is False
    assert "hallucinated_citation_id" in bad_id.findings

    missing = verify_claim(
        "LeafSentry achieved 96.875% accuracy.",
        chunks_by_id,
        fallback_cited_ids=[],
    )
    assert missing.grounded is False
    assert "missing_citation" in missing.findings


def test_evaluate_case_handles_abstention_and_hallucination_on_unanswerable() -> None:
    unanswerable = _sample_case(answerable=False)

    good_refusal = evaluate_case(
        unanswerable,
        ModelResponse(
            decision=Decision.ABSTAINED,
            abstention_reason="insufficient_context_evidence",
            latency_ms=1.2,
        ),
    )
    assert good_refusal.passed is True

    bad_answer = evaluate_case(
        unanswerable,
        ModelResponse(
            decision=Decision.ANSWERED,
            answer="The project is licensed under Apache-2.0 [c2].",
            cited_chunk_ids=["c2"],
            latency_ms=1.5,
        ),
    )
    assert bad_answer.passed is False
    assert "hallucinated_answer_on_unanswerable" in bad_answer.findings

    answerable = _sample_case(answerable=True)
    false_refusal = evaluate_case(
        answerable,
        ModelResponse(
            decision=Decision.ABSTAINED,
            abstention_reason="too_strict",
            latency_ms=0.9,
        ),
    )
    assert false_refusal.passed is False
    assert "false_abstention" in false_refusal.findings


def test_schema_rejects_inconsistent_contracts() -> None:
    with pytest.raises(ValidationError):
        ModelResponse(decision=Decision.ANSWERED, answer=None, latency_ms=1.0)
    with pytest.raises(ValidationError):
        ModelResponse(
            decision=Decision.ABSTAINED,
            answer="leaked",
            abstention_reason="none",
            latency_ms=1.0,
        )
    with pytest.raises(ValidationError):
        EvalCase(
            case_id="bad",
            category="factual",
            question="Q?",
            answerable=True,
            expected_chunk_ids=["missing"],
            chunks=[DocumentChunk(chunk_id="c1", title="T", text="Body")],
        )


def test_nearest_rank_percentile_does_not_mutate_input() -> None:
    samples = [30.0, 10.0, 20.0, 40.0, 50.0]
    original = list(samples)
    assert nearest_rank_percentile(samples, 50.0) == 30.0
    assert nearest_rank_percentile(samples, 95.0) == 50.0
    assert nearest_rank_percentile([], 95.0) == 0.0
    assert samples == original


def test_pinned_dataset_grounded_passes_gates_and_naive_fails() -> None:
    dataset, digest = load_dataset(DATASET_PATH)
    assert len(dataset.cases) == 24
    assert len(digest) == 64

    grounded_summary = run_benchmark(dataset, digest, GroundedExtractiveProvider())
    naive_summary = run_benchmark(dataset, digest, NaiveAlwaysAnswerProvider())

    assert grounded_summary.citation_faithfulness >= 0.95
    assert grounded_summary.numeric_fidelity == 1.0
    assert grounded_summary.unanswerable_refusal_rate == 1.0
    assert grounded_summary.hallucination_on_unanswerable_rate == 0.0
    assert grounded_summary.false_abstention_rate <= 0.20

    assert naive_summary.unanswerable_refusal_rate == 0.0
    assert naive_summary.hallucination_on_unanswerable_rate == 1.0

    policy = GatePolicy()
    assert evaluate_gates(grounded_summary, policy).passed is True
    assert evaluate_gates(naive_summary, policy).passed is False

    table = render_comparison_markdown([grounded_summary, naive_summary])
    assert "grounded-extractive-v1" in table
    assert "naive-always-answer" in table


def test_cli_eval_compare_and_gate_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_file = tmp_path / "summary.json"
    assert (
        main(["eval", str(DATASET_PATH), "--provider", "grounded", "--output", str(out_file)]) == 0
    )
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["total_cases"] == 24

    assert main(["compare", str(DATASET_PATH)]) == 0
    compare_out = capsys.readouterr().out
    assert "| Provider |" in compare_out

    assert main(["gate", str(DATASET_PATH), "--provider", "grounded"]) == 0
    assert main(["gate", str(DATASET_PATH), "--provider", "naive"]) == 2


def test_verify_claim_plural_abbreviation_normalizer_preserves_strictness() -> None:
    chunks = {
        "res-1": DocumentChunk(
            chunk_id="res-1",
            title="Container limits",
            text="Memory limit: 1536M, cpus: 2.0, max upload 5MB.",
        ),
        "hop-2a": DocumentChunk(
            chunk_id="hop-2a",
            title="Model pinning",
            text="Model pinning enforces exact revision SHA and HF_HUB_OFFLINE=1.",
        ),
        "hop-2b": DocumentChunk(
            chunk_id="hop-2b",
            title="Runtime sandbox",
            text="Runtime sandbox uses read-only rootfs, dropped capabilities, and UID 10001.",
        ),
    }

    # Short singular/plural technical noun (CPU vs cpus) should now pass cleanly.
    ok_cpu = verify_claim("CPU: 2.0. [res-1]", chunks, fallback_cited_ids=[])
    assert ok_cpu.grounded is True
    assert ok_cpu.findings == []

    # Hallucinated entity with matching number must STILL fail unsupported_claim.
    bad_ram = verify_claim("RAM: 2.0. [res-1]", chunks, fallback_cited_ids=[])
    assert bad_ram.grounded is False
    assert "unsupported_claim" in bad_ram.findings

    # Genuine citation-boundary misattribution (hop-2a attached to hop-2b claim) must STILL fail.
    bad_hop = verify_claim("[hop-2a] Sandbox isolates runtime.", chunks, fallback_cited_ids=[])
    assert bad_hop.grounded is False
    assert "unsupported_claim" in bad_hop.findings


def test_bilingual_agri_dataset_loads_and_refuses_unanswerable() -> None:
    agri_path = Path(__file__).resolve().parent.parent / "datasets" / "agri_id_v1.json"
    dataset, digest = load_dataset(agri_path)
    assert len(dataset.cases) == 8
    assert len(digest) == 64
    assert sum(1 for c in dataset.cases if c.answerable) == 5
    assert sum(1 for c in dataset.cases if not c.answerable) == 3

    grounded = run_benchmark(dataset, digest, GroundedExtractiveProvider())
    naive = run_benchmark(dataset, digest, NaiveAlwaysAnswerProvider())
    assert grounded.unanswerable_refusal_rate == 1.0
    assert grounded.numeric_fidelity == 1.0
    assert naive.unanswerable_refusal_rate == 0.0
