"""Command-line interface for running CiteGate evaluations and CI release gates."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from citegate import __version__
from citegate.evaluator import (
    evaluate_gates,
    load_dataset,
    render_comparison_markdown,
    render_gate_markdown,
    run_benchmark,
)
from citegate.providers import (
    AnswerProvider,
    GroundedExtractiveProvider,
    NaiveAlwaysAnswerProvider,
)
from citegate.schemas import GatePolicy
from citegate.traces import ReplayTraceProvider


def _build_provider(
    name: str,
    *,
    trace_path: Path | None = None,
    provider_name: str | None = None,
) -> AnswerProvider:
    if trace_path is not None:
        return ReplayTraceProvider.from_jsonl(trace_path, name=provider_name)
    if name == "grounded":
        return GroundedExtractiveProvider()
    if name == "naive":
        return NaiveAlwaysAnswerProvider()
    raise ValueError(f"unsupported provider: {name}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="citegate")
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_cmd = subparsers.add_parser("eval", help="Evaluate a provider on a pinned JSON dataset")
    eval_cmd.add_argument("dataset", type=Path)
    eval_cmd.add_argument("--provider", choices=["grounded", "naive"], default="grounded")
    eval_cmd.add_argument(
        "--trace",
        type=Path,
        default=None,
        help="Replay logged RAG or OpenAI chat-completion responses from a JSONL file",
    )
    eval_cmd.add_argument(
        "--provider-name",
        type=str,
        default=None,
        help="Optional label for a --trace replay run",
    )
    eval_cmd.add_argument("--output", type=Path, default=None)

    compare_cmd = subparsers.add_parser(
        "compare", help="Compare built-in grounded vs naive baselines as Markdown"
    )
    compare_cmd.add_argument("dataset", type=Path)

    gate_cmd = subparsers.add_parser(
        "gate", help="Run evaluation and enforce fail-closed CI release gates (exit 2 on failure)"
    )
    gate_cmd.add_argument("dataset", type=Path)
    gate_cmd.add_argument("--provider", choices=["grounded", "naive"], default="grounded")
    gate_cmd.add_argument(
        "--trace",
        type=Path,
        default=None,
        help="Replay logged RAG or OpenAI chat-completion responses from a JSONL file",
    )
    gate_cmd.add_argument(
        "--provider-name",
        type=str,
        default=None,
        help="Optional label for a --trace replay run",
    )
    gate_cmd.add_argument(
        "--format",
        choices=["json", "markdown"],
        default="json",
        help="Stdout format for gate output (default: json)",
    )
    gate_cmd.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Write a PR/CI Markdown gate report to this file (e.g. $GITHUB_STEP_SUMMARY)",
    )
    gate_cmd.add_argument("--min-faithfulness", type=float, default=0.90)
    gate_cmd.add_argument("--min-numeric-fidelity", type=float, default=0.95)
    gate_cmd.add_argument("--min-refusal-rate", type=float, default=0.90)
    gate_cmd.add_argument("--max-false-abstention", type=float, default=0.20)
    gate_cmd.add_argument("--max-p95-ms", type=float, default=1_500.0)
    gate_cmd.add_argument("--max-cost-per-1k", type=float, default=5.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    dataset, digest = load_dataset(args.dataset)

    if args.command == "eval":
        provider = _build_provider(
            args.provider,
            trace_path=args.trace,
            provider_name=args.provider_name,
        )
        summary = run_benchmark(dataset, digest, provider)
        rendered = json.dumps(summary.model_dump(mode="json"), indent=2)
        if args.output is not None:
            args.output.write_text(rendered + "\n", encoding="utf-8")
        else:
            print(rendered)
        return 0

    if args.command == "compare":
        summaries = [
            run_benchmark(dataset, digest, GroundedExtractiveProvider()),
            run_benchmark(dataset, digest, NaiveAlwaysAnswerProvider()),
        ]
        print(render_comparison_markdown(summaries))
        return 0

    if args.command == "gate":
        provider = _build_provider(
            args.provider,
            trace_path=args.trace,
            provider_name=args.provider_name,
        )
        summary = run_benchmark(dataset, digest, provider)
        policy = GatePolicy(
            min_citation_faithfulness=args.min_faithfulness,
            min_numeric_fidelity=args.min_numeric_fidelity,
            min_unanswerable_refusal_rate=args.min_refusal_rate,
            max_false_abstention_rate=args.max_false_abstention,
            max_p95_latency_ms=args.max_p95_ms,
            max_cost_usd_per_1k=args.max_cost_per_1k,
        )
        report = evaluate_gates(summary, policy)
        markdown_report = render_gate_markdown(summary, report)
        if args.summary_out is not None:
            args.summary_out.parent.mkdir(parents=True, exist_ok=True)
            args.summary_out.write_text(markdown_report + "\n", encoding="utf-8")
        if args.format == "markdown":
            print(markdown_report)
        else:
            print(json.dumps(report.model_dump(mode="json"), indent=2))
        return 0 if report.passed else 2

    raise AssertionError("unreachable command")


if __name__ == "__main__":
    raise SystemExit(main())
