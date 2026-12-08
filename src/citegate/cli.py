"""Command-line interface for running CiteGate evaluations and CI release gates."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from citegate.evaluator import (
    evaluate_gates,
    load_dataset,
    render_comparison_markdown,
    run_benchmark,
)
from citegate.providers import (
    AnswerProvider,
    GroundedExtractiveProvider,
    NaiveAlwaysAnswerProvider,
)
from citegate.schemas import GatePolicy


def _build_provider(name: str) -> AnswerProvider:
    if name == "grounded":
        return GroundedExtractiveProvider()
    if name == "naive":
        return NaiveAlwaysAnswerProvider()
    raise ValueError(f"unsupported provider: {name}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="citegate")
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_cmd = subparsers.add_parser("eval", help="Evaluate a provider on a pinned JSON dataset")
    eval_cmd.add_argument("dataset", type=Path)
    eval_cmd.add_argument("--provider", choices=["grounded", "naive"], default="grounded")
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
        summary = run_benchmark(dataset, digest, _build_provider(args.provider))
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
        summary = run_benchmark(dataset, digest, _build_provider(args.provider))
        policy = GatePolicy(
            min_citation_faithfulness=args.min_faithfulness,
            min_numeric_fidelity=args.min_numeric_fidelity,
            min_unanswerable_refusal_rate=args.min_refusal_rate,
            max_false_abstention_rate=args.max_false_abstention,
            max_p95_latency_ms=args.max_p95_ms,
            max_cost_usd_per_1k=args.max_cost_per_1k,
        )
        report = evaluate_gates(summary, policy)
        print(json.dumps(report.model_dump(mode="json"), indent=2))
        return 0 if report.passed else 2

    raise AssertionError("unreachable command")


if __name__ == "__main__":
    raise SystemExit(main())
