"""Dataset loader, benchmark runner, percentile calculation, and release gate checks."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from citegate.providers import AnswerProvider
from citegate.schemas import (
    BenchmarkSummary,
    Decision,
    EvalDataset,
    GateCheckResult,
    GatePolicy,
    GateReport,
)
from citegate.verifier import evaluate_case


def load_dataset(path: Path) -> tuple[EvalDataset, str]:
    """Load and validate an evaluation dataset alongside its exact SHA-256 digest."""
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    payload = json.loads(raw_bytes.decode("utf-8"))
    return EvalDataset.model_validate(payload), digest


def nearest_rank_percentile(values: list[float], percentile: float) -> float:
    """Compute nearest-rank percentile without mutating the caller's list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil((percentile / 100.0) * len(ordered)))
    return round(ordered[min(rank - 1, len(ordered) - 1)], 3)


def run_benchmark(
    dataset: EvalDataset,
    dataset_sha256: str,
    provider: AnswerProvider,
    *,
    min_overlap: float = 0.45,
) -> BenchmarkSummary:
    """Execute a provider over every case in a pinned dataset and aggregate metrics."""
    case_results = [
        evaluate_case(case, provider.answer(case), min_overlap=min_overlap)
        for case in dataset.cases
    ]
    total = len(case_results)
    answerable = [item for item in case_results if item.answerable]
    unanswerable = [item for item in case_results if not item.answerable]

    answered = [item for item in case_results if item.decision is Decision.ANSWERED]
    abstained = [item for item in case_results if item.decision is Decision.ABSTAINED]

    faithfulness_scores = [
        item.citation_faithfulness for item in answered if item.citation_faithfulness is not None
    ]
    numeric_scores = [
        item.numeric_fidelity for item in answered if item.numeric_fidelity is not None
    ]

    expected_hits = sum(1 for item in answerable if item.expected_citation_hit)
    unanswerable_refused = sum(1 for item in unanswerable if item.decision is Decision.ABSTAINED)
    unanswerable_hallucinated = sum(
        1 for item in unanswerable if item.decision is Decision.ANSWERED
    )
    false_abstentions = sum(1 for item in answerable if item.decision is Decision.ABSTAINED)

    latencies = [item.latency_ms for item in case_results]
    total_cost = sum(item.cost_usd for item in case_results)

    return BenchmarkSummary(
        dataset_name=dataset.name,
        dataset_sha256=dataset_sha256,
        provider_name=provider.name,
        total_cases=total,
        answerable_cases=len(answerable),
        unanswerable_cases=len(unanswerable),
        answered_count=len(answered),
        abstained_count=len(abstained),
        case_pass_rate=round(sum(1 for item in case_results if item.passed) / total, 4),
        citation_faithfulness=(
            round(sum(faithfulness_scores) / len(faithfulness_scores), 4)
            if faithfulness_scores
            else 1.0
        ),
        numeric_fidelity=(
            round(sum(numeric_scores) / len(numeric_scores), 4) if numeric_scores else 1.0
        ),
        expected_citation_recall=(round(expected_hits / len(answerable), 4) if answerable else 1.0),
        unanswerable_refusal_rate=(
            round(unanswerable_refused / len(unanswerable), 4) if unanswerable else 1.0
        ),
        hallucination_on_unanswerable_rate=(
            round(unanswerable_hallucinated / len(unanswerable), 4) if unanswerable else 0.0
        ),
        false_abstention_rate=(
            round(false_abstentions / len(answerable), 4) if answerable else 0.0
        ),
        p50_latency_ms=nearest_rank_percentile(latencies, 50.0),
        p95_latency_ms=nearest_rank_percentile(latencies, 95.0),
        cost_usd_per_1k=round((total_cost / total) * 1_000.0, 4),
        cases=case_results,
    )


def evaluate_gates(summary: BenchmarkSummary, policy: GatePolicy) -> GateReport:
    """Apply fail-closed promotion thresholds to a benchmark summary."""
    checks = [
        GateCheckResult(
            metric="citation_faithfulness",
            observed=summary.citation_faithfulness,
            threshold=f">= {policy.min_citation_faithfulness:.2f}",
            passed=summary.citation_faithfulness >= policy.min_citation_faithfulness,
        ),
        GateCheckResult(
            metric="numeric_fidelity",
            observed=summary.numeric_fidelity,
            threshold=f">= {policy.min_numeric_fidelity:.2f}",
            passed=summary.numeric_fidelity >= policy.min_numeric_fidelity,
        ),
        GateCheckResult(
            metric="unanswerable_refusal_rate",
            observed=summary.unanswerable_refusal_rate,
            threshold=f">= {policy.min_unanswerable_refusal_rate:.2f}",
            passed=summary.unanswerable_refusal_rate >= policy.min_unanswerable_refusal_rate,
        ),
        GateCheckResult(
            metric="false_abstention_rate",
            observed=summary.false_abstention_rate,
            threshold=f"<= {policy.max_false_abstention_rate:.2f}",
            passed=summary.false_abstention_rate <= policy.max_false_abstention_rate,
        ),
        GateCheckResult(
            metric="p95_latency_ms",
            observed=summary.p95_latency_ms,
            threshold=f"<= {policy.max_p95_latency_ms:.1f}",
            passed=summary.p95_latency_ms <= policy.max_p95_latency_ms,
        ),
        GateCheckResult(
            metric="cost_usd_per_1k",
            observed=summary.cost_usd_per_1k,
            threshold=f"<= {policy.max_cost_usd_per_1k:.2f}",
            passed=summary.cost_usd_per_1k <= policy.max_cost_usd_per_1k,
        ),
    ]
    return GateReport(
        passed=all(check.passed for check in checks),
        provider_name=summary.provider_name,
        dataset_name=summary.dataset_name,
        checks=checks,
    )


def render_comparison_markdown(summaries: list[BenchmarkSummary]) -> str:
    """Render a compact Markdown benchmark comparison table."""
    header = (
        "| Provider | Pass Rate | Citation Faithfulness | Numeric Fidelity "
        "| Unanswerable Refusal | False Abstention | P95 Latency (ms) | Cost / 1k ($) |"
    )
    lines = [
        header,
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.provider_name}` | {s.case_pass_rate:.1%} | {s.citation_faithfulness:.1%} "
            f"| {s.numeric_fidelity:.1%} | {s.unanswerable_refusal_rate:.1%} "
            f"| {s.false_abstention_rate:.1%} | {s.p95_latency_ms:.2f} | {s.cost_usd_per_1k:.4f} |"
        )
    return "\n".join(lines)


def _format_gate_value(metric: str, value: float) -> str:
    if metric == "p95_latency_ms":
        return f"{value:.2f} ms"
    if metric == "cost_usd_per_1k":
        return f"${value:.4f}"
    return f"{value:.1%}"


def render_gate_markdown(
    summary: BenchmarkSummary,
    report: GateReport,
    *,
    max_failures: int = 8,
) -> str:
    """Render a PR-ready Markdown CI gate summary with per-check status and failing cases."""
    verdict = "PASS" if report.passed else "FAIL"
    passed_cases = sum(1 for item in summary.cases if item.passed)
    lines = [
        f"## CiteGate Release Gate — **{verdict}**",
        "",
        f"- **Provider:** `{summary.provider_name}`",
        f"- **Dataset:** `{summary.dataset_name}` (`{summary.dataset_sha256[:12]}`)",
        (
            f"- **Cases:** {passed_cases}/{summary.total_cases} passed "
            f"({summary.case_pass_rate:.1%}) · {summary.answered_count} answered · "
            f"{summary.abstained_count} abstained"
        ),
        "",
        "| Gate Check | Observed | Threshold | Status |",
        "| --- | ---: | ---: | :---: |",
    ]
    for check in report.checks:
        status = "PASS" if check.passed else "**FAIL**"
        lines.append(
            f"| `{check.metric}` | {_format_gate_value(check.metric, check.observed)} "
            f"| `{check.threshold}` | {status} |"
        )

    failures = [item for item in summary.cases if not item.passed]
    if failures:
        lines.extend(["", f"### Failing Cases ({len(failures)})", ""])
        lines.append("| Case ID | Category | Decision | Findings |")
        lines.append("| --- | --- | --- | --- |")
        for case in failures[:max_failures]:
            findings_str = ", ".join(f"`{f}`" for f in case.findings) or "`failed`"
            lines.append(
                f"| `{case.case_id}` | `{case.category}` | `{case.decision.value}` "
                f"| {findings_str} |"
            )
        remaining = len(failures) - max_failures
        if remaining > 0:
            lines.append("")
            lines.append(f"_… and {remaining} more failing case(s)._")

    return "\n".join(lines)
