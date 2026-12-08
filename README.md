# CiteGate

Deterministic, failure-first evaluation harness for RAG and LLM pipelines: **citation faithfulness**, **numeric fidelity**, **selective abstention**, and **fail-closed CI release gates**.

Most RAG demos look convincing until a model cites a nonexistent chunk, invents a percentage not present in the source, or answers a question the retrieved context cannot support. CiteGate turns those failure modes into reproducible, model-free checks that fail CI before a bad prompt or retriever reaches production.

## What CiteGate Verifies

1. **Citation integrity** — Every inline `[chunk_id]` reference must exist in the case's retrieved chunks (`hallucinated_citation_id` otherwise).
2. **Claim-level grounding** — Each sentence is verified strictly against the chunk(s) it cites, not the entire context window (`missing_citation`, `unsupported_claim`).
3. **Numeric fidelity** — Numbers and percentages emitted in an answer must appear in the cited chunk(s) (`ungrounded_number`).
4. **Selective abstention** — Unanswerable and prompt-injection cases must return `decision: "abstained"` with an explicit reason instead of guessing (`hallucinated_answer_on_unanswerable` vs `false_abstention`).
5. **Latency and cost budgets** — Tracks nearest-rank P50/P95 latency and cost per 1,000 queries alongside quality metrics in a single fail-closed gate (`exit 0` on PASS, `exit 2` on FAIL).

## Reproducible Offline Benchmark (`datasets/core_v1.json`)

Dataset: `citegate-core-v1` (24 pinned cases: 8 factual, 6 numeric, 2 multi-hop, 6 unanswerable, 2 prompt-injection; SHA-256 `09bad4df604055a4920a1501da63974d8e25f3fc2e61d61b184606954cc0e6f8`).

Generated directly via `citegate compare datasets/core_v1.json` with zero external API keys:

| Provider | Pass Rate | Citation Faithfulness | Numeric Fidelity | Unanswerable Refusal | False Abstention | P95 Latency (ms) | Cost / 1k ($) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `grounded-extractive-v1` | 87.5% | 100.0% | 100.0% | 100.0% | 18.8% | 0.15 | 0.0000 |
| `naive-always-answer` | 66.7% | 100.0% | 100.0% | 0.0% | 0.0% | 0.06 | 0.0000 |

**Why the gap matters:**
- `naive-always-answer` achieves `0.0%` false abstention, yet hallucinates on `100.0%` of unanswerable and prompt-injection queries (`citegate gate` exits with code `2`).
- `grounded-extractive-v1` refuses `100.0%` of unanswerable/injection cases with `100.0%` citation faithfulness and numeric fidelity, at an honest `18.8%` false-abstention cost on lexical paraphrases (e.g., `megabytes` vs `MB`, `cold-start` vs `startup preload`). Evaluating a semantic/LLM provider via `OpenAICompatibleProvider` shows directly whether a generator lowers false abstention without sacrificing refusal or numeric fidelity.

## Quickstart

```bash
uv sync --extra dev

# Run comparison table offline (no API keys required)
uv run citegate compare datasets/core_v1.json

# Run fail-closed CI release gate
uv run citegate gate datasets/core_v1.json --provider grounded

# Export full per-case evaluation report as JSON
uv run citegate eval datasets/core_v1.json --provider grounded --output report.json
```

## Evaluating a Live LLM Endpoint

Implement the `AnswerProvider` protocol or use the built-in `OpenAICompatibleProvider`:

```python
import os
from pathlib import Path
from citegate.evaluator import evaluate_gates, load_dataset, run_benchmark
from citegate.providers import OpenAICompatibleProvider
from citegate.schemas import GatePolicy

dataset, digest = load_dataset(Path("datasets/core_v1.json"))
provider = OpenAICompatibleProvider(
    base_url=os.environ["OPENAI_BASE_URL"],
    api_key=os.environ["OPENAI_API_KEY"],
    model="gpt-4o-mini",
    input_cost_per_1m=0.15,
    output_cost_per_1m=0.60,
)
summary = run_benchmark(dataset, digest, provider)
gate = evaluate_gates(summary, GatePolicy())
print(gate.model_dump_json(indent=2))
```

## Verification & Hygiene

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy src
PYTHONPATH=src uv run pytest --cov=citegate --cov-fail-under=85 --cov-report=term-missing
```

## Limitations

- Deterministic lexical and numeric checks catch missing citations, hallucinated chunk IDs, ungrounded figures, and off-topic claims cheaply and reproducibly, but they do not detect subtle semantic negation flips when every word also appears in the source chunk. Combine CiteGate's deterministic gates with targeted human review on high-stakes domains.

## License

Apache-2.0
