# CiteGate

Deterministic, failure-first evaluation harness for RAG and LLM pipelines: **citation faithfulness**, **numeric fidelity**, **selective abstention**, and **fail-closed CI release gates**.

Most RAG demos look convincing until a model cites a nonexistent chunk, invents a percentage not present in the source, or answers a question the retrieved context cannot support. CiteGate turns those failure modes into reproducible, model-free checks that fail CI before a bad prompt or retriever reaches production.

## What CiteGate Verifies

1. **Citation integrity** — Every inline `[chunk_id]` reference must exist in the case's retrieved chunks (`hallucinated_citation_id` otherwise).
2. **Claim-level grounding** — Each sentence is verified strictly against the chunk(s) it cites, not the entire context window (`missing_citation`, `unsupported_claim`).
3. **Numeric fidelity (EN/ID + SI units)** — Numbers, percentages, attached SI units (`100mm`, `1500m`, `33.6ms`), and Indonesian/English separators (`1.500`, `1,500`, `0,75`, `78,85%`) emitted in an answer must match the cited chunk(s) (`ungrounded_number`).
4. **Deterministic negation-flip guard (`v0.4.0`)** — Aligns claim clauses against cited sentences/sub-clauses to catch English and Indonesian polarity inversions (`not`/`never`/`without`/`tidak`/`bukan`/`tanpa`) even when lexical overlap is 100% (`negation_mismatch`), without false-flagging faithful contrast clauses.
5. **Selective abstention** — Unanswerable and prompt-injection cases must return `decision: "abstained"` with an explicit reason instead of guessing (`hallucinated_answer_on_unanswerable` vs `false_abstention`).
6. **Latency and cost budgets** — Tracks nearest-rank P50/P95 latency and cost per 1,000 queries alongside quality metrics in a single fail-closed gate (`exit 0` on PASS, `exit 2` on FAIL).

## Reproducible Offline Benchmark (`datasets/core_v1.json`)

Dataset: `citegate-core-v1` (24 pinned cases: 8 factual, 6 numeric, 2 multi-hop, 6 unanswerable, 2 prompt-injection; SHA-256 `09bad4df604055a4920a1501da63974d8e25f3fc2e61d61b184606954cc0e6f8`).

Generated directly via `citegate compare datasets/core_v1.json` with zero external API keys:

| Provider | Pass Rate | Citation Faithfulness | Numeric Fidelity | Unanswerable Refusal | False Abstention | P95 Latency (ms) | Cost / 1k ($) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `grounded-extractive-v1` | 87.5% | 100.0% | 100.0% | 100.0% | 18.8% | 0.12 | 0.0000 |
| `naive-always-answer` | 66.7% | 100.0% | 100.0% | 0.0% | 0.0% | 0.03 | 0.0000 |

### Live LLM Evaluation Snapshot (`reports/llm_eval_2026-12-08.json`)

Evaluated on December 8, 2026 against the same pinned 24-case dataset (`datasets/core_v1.json`, `temperature=0.0`) via `OpenAICompatibleProvider` — full per-case answers and findings are committed in [`reports/llm_eval_2026-12-08.json`](reports/llm_eval_2026-12-08.json):

| Provider | Pass Rate | Citation Faithfulness | Numeric Fidelity | Unanswerable Refusal | False Abstention | P50 Latency (ms) | P95 Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `grounded-extractive-v1` (offline) | 87.5% (21/24) | 100.0% | 100.0% | 100.0% | 18.8% | 0.05 | 0.12 |
| `naive-always-answer` (offline) | 66.7% (16/24) | 100.0% | 100.0% | 0.0% | 0.0% | 0.02 | 0.03 |
| `llm:deepseek-v4-1-flash` | 95.8% (23/24) | 97.9% | 100.0% | 100.0% | 0.0% | 1,341.12 | 9,282.61 |
| `llm:glm-5.2` | 95.8% (23/24) | 98.8% | 100.0% | 100.0% | 0.0% | 1,582.40 | 2,544.82 |

**What the comparison shows:**
- `naive-always-answer` achieves `0.0%` false abstention, yet hallucinates on `100.0%` of unanswerable and prompt-injection queries (`citegate gate` exits with code `2`).
- `grounded-extractive-v1` refuses `100.0%` of unanswerable/injection cases with `100.0%` citation faithfulness and numeric fidelity, at an honest `18.8%` false-abstention cost on lexical paraphrases (`num-06`, `hop-01`, `hop-02`).
- Both live LLMs cut false abstention to `0.0%` while preserving `100.0%` refusal and `100.0%` numeric fidelity — and CiteGate still caught one subtle `unsupported_claim` finding on each model (`num-04` on DeepSeek, `hop-02` on GLM-5.2) plus a 3.6x P95 tail-latency gap (`2.54s` vs `9.28s`).

### Bilingual Indonesian Agronomy Benchmark (`datasets/agri_id_v1.json`, `v0.5.1` replay)

Re-evaluated under `v0.5.1` guards (including EN/ID SI-unit normalization and clause-boundary negation alignment) against the 8-case Indonesian agronomy suite (`reports/llm_eval_v0.5.1_2026-12-09.json`):

| Provider | Pass Rate | Citation Faithfulness | Numeric Fidelity | Unanswerable Refusal | P50 Latency (ms) | P95 Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `grounded-extractive-v1` (offline) | 100.0% (8/8) | 100.0% | 100.0% | 100.0% | 0.08 | 0.19 |
| `naive-always-answer` (offline) | 62.5% (5/8) | 100.0% | 100.0% | 0.0% | 0.04 | 0.07 |
| `llm:deepseek-v4-1-flash` | 100.0% (8/8) | 100.0% | 100.0% | 100.0% | 834.10 | 15,875.20 |
| `llm:glm-5.2` | 87.5% (7/8) | 100.0% | 100.0% | 66.7% | 1,341.90 | 1,989.70 |

On Indonesian agronomy cases, `deepseek-v4-1-flash` achieved `8/8` pass with `100%` refusal at a steep `15.88s` P95 tail, while `glm-5.2` held a tight `1.99s` P95 tail yet hallucinated on an Indonesian unanswerable case (`agri-unans-02`, caught fail-closed by `citegate gate`).

## Quickstart

Install directly from PyPI (`pip` or `uv`):

```bash
pip install citegate-eval
# CLI binary and Python import remain `citegate`
citegate --version
citegate --help
```

Or run from a local checkout:

```bash
uv sync --extra dev

# Run comparison table offline (no API keys required)
uv run citegate compare datasets/core_v1.json

# Run fail-closed CI release gate
uv run citegate gate datasets/core_v1.json --provider grounded

# Export full per-case evaluation report as JSON
uv run citegate eval datasets/core_v1.json --provider grounded --output report.json

# Replay logged RAG / OpenAI JSONL traces offline & emit a PR-ready Markdown gate summary (v0.3.0)
uv run citegate gate datasets/agri_id_v1.json \
  --trace examples/agri_id_v1_traces.jsonl \
  --provider-name "rag-candidate" \
  --format markdown \
  --summary-out gate-summary.md
```

## Use as a GitHub Action (`v0.5.3`)

Drop CiteGate directly into any pull-request workflow without installing dependencies manually — it replays your JSONL traces, enforces quality/latency/cost thresholds (`exit 2` on failure), and appends a Markdown report to `$GITHUB_STEP_SUMMARY`:

```yaml
- uses: actions/checkout@v4
- uses: sadisad/citegate@v0.5.3
  with:
    dataset: datasets/agri_id_v1.json
    trace: examples/agri_id_v1_traces.jsonl
    provider-name: "rag-candidate"
    min-faithfulness: "0.95"
    min-numeric-fidelity: "1.0"
```

## Offline Trace Replay & GitHub Actions PR Gates (`v0.3.0`)

Most engineering teams already log RAG / OpenAI responses to JSONL rather than exposing live API keys inside every PR workflow. `v0.3.0` adds:

- **Fail-closed JSONL trace replay (`--trace` / `ReplayTraceProvider`)** accepting direct CiteGate records (`case_id`, `decision`, `answer`/`abstention_reason`), flat text records (`answer`/`content` with `ABSTAIN: <reason>` detection), and raw OpenAI Chat Completions payloads (`response.choices[0].message.content` + `response.usage`). Duplicate IDs, malformed lines, or missing dataset cases fail closed immediately.
- **PR-ready Markdown gate summaries (`--format markdown`, `--summary-out`)** listing PASS/FAIL verdict, metric thresholds, and top failing cases with exact verifier findings — ready for `$GITHUB_STEP_SUMMARY` or automated PR comments (see [`examples/github-actions-pr-gate.yml`](examples/github-actions-pr-gate.yml)).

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

## v0.2.0 Benchmark Snapshot (`core_v1` + Bilingual `agri_id_v1`)

`v0.2.0` adds deterministic plural normalization for short technical nouns (`cpus` -> `cpu`, `gpus` -> `gpu`) without relaxing unsupported-claim detection, and introduces `datasets/agri_id_v1.json` — an 8-case bilingual Indonesian/English family-farm agronomy suite (5 answerable, 3 unanswerable/prompt-injection). Full sanitized outputs are committed in [`reports/llm_eval_v0.2.0_2026-12-08.json`](reports/llm_eval_v0.2.0_2026-12-08.json).

### `datasets/core_v1.json` (24 cases)

| Provider | Pass | Faithfulness | Numeric | Refusal (8) | False Abstention (16) | P50 | P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `grounded-extractive-v1` (offline) | 21/24 | 100.0% | 100.0% | 100.0% | 18.8% | 0.1 ms | 0.1 ms |
| `naive-always-answer` (offline) | 16/24 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0 ms | 0.0 ms |
| `llm:deepseek-v4-1-flash` | 22/24 | 97.9% | 96.9% | 100.0% | 0.0% | 989.2 ms | 2123.0 ms |
| `llm:glm-5.2` | 24/24 | 100.0% | 100.0% | 100.0% | 0.0% | 1312.0 ms | 1646.4 ms |

### `datasets/agri_id_v1.json` (8 bilingual ID/EN cases)

| Provider | Pass | Faithfulness | Numeric | Refusal (3) | False Abstention (5) | P50 | P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `grounded-extractive-v1` (offline) | 8/8 | 100.0% | 100.0% | 100.0% | 0.0% | 0.1 ms | 0.2 ms |
| `naive-always-answer` (offline) | 5/8 | 100.0% | 100.0% | 0.0% | 0.0% | 0.0 ms | 0.1 ms |
| `llm:deepseek-v4-1-flash` | 8/8 | 100.0% | 100.0% | 100.0% | 0.0% | 834.1 ms | 15875.2 ms |
| `llm:glm-5.2` | 7/8 | 100.0% | 100.0% | 66.7% | 0.0% | 1341.9 ms | 1989.7 ms |

> Key v0.2.0 findings: normalizing `cpus -> cpu` eliminated the `num-04` false negative on both live models while keeping citation-boundary and hallucinated-entity checks strict; the new Indonesian/English family-farm suite immediately surfaced a cross-lingual unanswerable-abstention miss (`agri-unans-02` on `glm-5.2`) alongside a 15.9s P95 tail-latency spike on `deepseek-v4-1-flash`.

## Verification & Hygiene

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy src
PYTHONPATH=src uv run pytest --cov=citegate --cov-fail-under=85 --cov-report=term-missing
```

## Limitations

- Deterministic lexical, numeric, clause-level negation, and directional/antonym checks catch missing citations, hallucinated chunk IDs, ungrounded figures, off-topic claims, explicit EN/ID negation flips (`not`/`never`/`without`/`tidak`/`bukan`/`tanpa`), and direct EN/ID directional/policy antonym inversions (`increase`/`decrease`, `allow`/`block`, `required`/`optional`, `before`/`after` on the same event, `naik`/`turun`, `wajib`/`opsional`) cheaply and reproducibly. Subtle multi-sentence paraphrases or implicit domain contradictions outside the deterministic lexicon remain outside model-free scope — combine CiteGate's Layer-1 gates with targeted human review on high-stakes domains.

## License

Apache-2.0
