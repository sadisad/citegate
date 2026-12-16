"""CiteGate: deterministic citation faithfulness and abstention evaluation for RAG/LLM systems."""

from __future__ import annotations

from citegate.evaluator import render_gate_markdown
from citegate.traces import ReplayTraceProvider, TraceLoadError, load_trace_jsonl
from citegate.verifier import (
    detect_antonym_contradiction,
    detect_negation_flip,
    extract_numbers,
    has_negation,
)

__all__ = [
    "ReplayTraceProvider",
    "TraceLoadError",
    "__version__",
    "detect_antonym_contradiction",
    "detect_negation_flip",
    "extract_numbers",
    "has_negation",
    "load_trace_jsonl",
    "render_gate_markdown",
]

__version__ = "0.6.0"
