"""CiteGate: deterministic citation faithfulness and abstention evaluation for RAG/LLM systems."""

from __future__ import annotations

from citegate.evaluator import render_gate_markdown
from citegate.traces import ReplayTraceProvider, TraceLoadError, load_trace_jsonl

__all__ = [
    "ReplayTraceProvider",
    "TraceLoadError",
    "__version__",
    "load_trace_jsonl",
    "render_gate_markdown",
]

__version__ = "0.3.0"
