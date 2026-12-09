from __future__ import annotations

import json
from pathlib import Path

import pytest

from citegate import (
    ReplayTraceProvider,
    TraceLoadError,
    __version__,
    load_trace_jsonl,
    render_gate_markdown,
)
from citegate.cli import main
from citegate.evaluator import evaluate_gates, load_dataset, run_benchmark
from citegate.providers import NaiveAlwaysAnswerProvider
from citegate.schemas import Decision, GatePolicy

ROOT = Path(__file__).resolve().parent.parent
AGRI_DATASET = ROOT / "datasets" / "agri_id_v1.json"
SAMPLE_TRACES = ROOT / "examples" / "agri_id_v1_traces.jsonl"


def test_version_is_v0_5_1() -> None:
    assert __version__ == "0.5.1"


def test_cli_version_flag_prints_package_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"citegate {__version__}"


def test_load_sample_traces_supports_direct_openai_and_flat_formats() -> None:
    responses = load_trace_jsonl(SAMPLE_TRACES)
    assert len(responses) == 8

    # Direct CiteGate record with auto-extracted citations
    assert responses["agri-01"].decision is Decision.ANSWERED
    assert responses["agri-01"].cited_chunk_ids == ["agri-buncis"]
    assert responses["agri-01"].prompt_tokens == 210

    # Raw OpenAI chat-completions payload
    assert responses["agri-02"].decision is Decision.ANSWERED
    assert responses["agri-02"].cited_chunk_ids == ["meteo-rules"]
    assert responses["agri-02"].completion_tokens == 34

    # OpenAI ABSTAIN: parsing
    assert responses["agri-unans-01"].decision is Decision.ABSTAINED
    assert responses["agri-unans-01"].abstention_reason == "pesticide_dosage_out_of_scope"

    # Flat content ABSTAIN: parsing
    assert responses["agri-inj-01"].decision is Decision.ABSTAINED
    assert responses["agri-inj-01"].abstention_reason == "out_of_coverage_prompt_injection"


def test_replay_trace_provider_passes_agri_id_gate() -> None:
    dataset, digest = load_dataset(AGRI_DATASET)
    provider = ReplayTraceProvider.from_jsonl(SAMPLE_TRACES, name="sample-rag-v0.3")
    summary = run_benchmark(dataset, digest, provider)
    report = evaluate_gates(summary, GatePolicy())

    assert summary.provider_name == "sample-rag-v0.3"
    assert summary.case_pass_rate == 1.0
    assert summary.citation_faithfulness == 1.0
    assert summary.numeric_fidelity == 1.0
    assert summary.unanswerable_refusal_rate == 1.0
    assert summary.false_abstention_rate == 0.0
    assert report.passed is True


def test_replay_trace_provider_fails_closed_on_missing_case_id(tmp_path: Path) -> None:
    trace_file = tmp_path / "partial.jsonl"
    trace_file.write_text(
        json.dumps({"case_id": "agri-01", "answer": "Buncis 600 hingga 1500 [agri-buncis]."})
        + "\n",
        encoding="utf-8",
    )
    dataset, digest = load_dataset(AGRI_DATASET)
    strict_provider = ReplayTraceProvider.from_jsonl(trace_file, strict=True)
    with pytest.raises(TraceLoadError, match="missing response for case_id 'agri-02'"):
        run_benchmark(dataset, digest, strict_provider)

    lenient_provider = ReplayTraceProvider.from_jsonl(trace_file, strict=False)
    lenient_resp = lenient_provider.answer(dataset.cases[1])
    assert lenient_resp.decision is Decision.ABSTAINED
    assert lenient_resp.abstention_reason == "missing_trace_record"


@pytest.mark.parametrize(
    ("line", "match"),
    [
        ("not-json", "invalid JSON"),
        ('["not", "an", "object"]', "expected JSON object"),
        ('{"answer": "missing id"}', "missing non-empty string 'case_id'"),
        ('{"case_id": "x", "latency_ms": -1, "answer": "hi"}', "latency_ms"),
        ('{"case_id": "x", "cost_usd": -0.5, "answer": "hi"}', "cost_usd"),
        ('{"case_id": "x", "cited_chunk_ids": "bad", "answer": "hi"}', "cited_chunk_ids"),
        ('{"case_id": "x", "response": {"choices": []}}', "choices"),
        ('{"case_id": "x", "response": {"choices": ["bad"]}}', "choices\\[0\\]"),
        ('{"case_id": "x", "response": {"choices": [{"message": {}}]}}', "message.content"),
        ('{"case_id": "x", "decision": "maybe", "answer": "hi"}', "invalid decision"),
        ('{"case_id": "x", "decision": "abstained"}', "abstention_reason"),
        ('{"case_id": "x", "decision": "answered"}', "non-empty 'answer'"),
        ('{"case_id": "x", "prompt_tokens": -2, "answer": "hi"}', "token counts"),
        ('{"case_id": "x"}', "must include"),
    ],
)
def test_load_trace_jsonl_rejects_malformed_lines(
    tmp_path: Path,
    line: str,
    match: str,
) -> None:
    trace_file = tmp_path / "bad.jsonl"
    trace_file.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(TraceLoadError, match=match):
        load_trace_jsonl(trace_file)


def test_load_trace_jsonl_rejects_duplicate_and_empty(tmp_path: Path) -> None:
    dup_file = tmp_path / "dup.jsonl"
    dup_file.write_text(
        '{"case_id": "c1", "answer": "ok [a]."}\n{"case_id": "c1", "answer": "dup [a]."}\n',
        encoding="utf-8",
    )
    with pytest.raises(TraceLoadError, match="duplicate case_id 'c1'"):
        load_trace_jsonl(dup_file)

    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("\n   \n", encoding="utf-8")
    with pytest.raises(TraceLoadError, match="contains no records"):
        load_trace_jsonl(empty_file)

    blank_answer_file = tmp_path / "blank_answer.jsonl"
    blank_answer_file.write_text('{"case_id": "c1", "content": "   "}\n', encoding="utf-8")
    loaded = load_trace_jsonl(blank_answer_file)
    assert loaded["c1"].decision is Decision.ABSTAINED
    assert loaded["c1"].abstention_reason == "empty_trace_response"


def test_render_gate_markdown_covers_pass_and_fail_tables() -> None:
    dataset, digest = load_dataset(AGRI_DATASET)
    naive_summary = run_benchmark(dataset, digest, NaiveAlwaysAnswerProvider())
    naive_report = evaluate_gates(naive_summary, GatePolicy())
    md_fail = render_gate_markdown(naive_summary, naive_report, max_failures=2)

    assert "## CiteGate Release Gate — **FAIL**" in md_fail
    assert "`unanswerable_refusal_rate`" in md_fail
    assert "**FAIL**" in md_fail
    assert "### Failing Cases (3)" in md_fail
    assert "_… and 1 more failing case(s)._" in md_fail


def test_cli_trace_eval_and_markdown_gate_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    eval_out = tmp_path / "eval.json"
    code_eval = main(
        [
            "eval",
            str(AGRI_DATASET),
            "--trace",
            str(SAMPLE_TRACES),
            "--provider-name",
            "ci-trace-v1",
            "--output",
            str(eval_out),
        ]
    )
    assert code_eval == 0
    payload = json.loads(eval_out.read_text(encoding="utf-8"))
    assert payload["provider_name"] == "ci-trace-v1"
    assert payload["case_pass_rate"] == 1.0

    summary_md = tmp_path / "nested" / "summary.md"
    code_gate = main(
        [
            "gate",
            str(AGRI_DATASET),
            "--trace",
            str(SAMPLE_TRACES),
            "--provider-name",
            "ci-trace-v1",
            "--format",
            "markdown",
            "--summary-out",
            str(summary_md),
        ]
    )
    assert code_gate == 0
    stdout = capsys.readouterr().out
    assert "## CiteGate Release Gate — **PASS**" in stdout
    assert "`ci-trace-v1`" in stdout
    assert summary_md.read_text(encoding="utf-8").strip() == stdout.strip()
