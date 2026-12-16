# Changelog

All notable changes to CiteGate are documented in this file.

## [0.6.0] - 2026-12-16

### Added
- Clause-aware bilingual (English + Indonesian) antonym and directional contradiction detector (`detect_antonym_contradiction()`, finding `antonym_contradiction`) covering directional (`increase`/`decrease`, `higher`/`lower`, `naik`/`turun`, `meningkat`/`menurun`), permission (`allow`/`deny`, `enable`/`block`, `aktif`/`nonaktif`), obligation (`required`/`optional`, `wajib`/`opsional`), outcome (`pass`/`fail`, `accept`/`reject`, `lulus`/`gagal`), comparison (`above`/`below`, `maximum`/`minimum`), temporal (`before`/`after`, `sebelum`/`setelah` with object-scoped landmark verification), inclusion (`include`/`exclude`), safety (`safe`/`unsafe`, `aman`/`berbahaya`), and state (`valid`/`invalid`, `public`/`private`) axes.
- Double-inversion immunity (opposite antonym + opposite negation polarity is not flagged), neutral range neutralization (clauses naming both ends of an axis such as "increase or decrease"), and temporal-landmark scoping validated at 0 false positives across all 132 archived live LLM claims in `reports/llm_eval_v0.5.1_2026-12-09.json`.
- Dedicated test suite `tests/test_v06_antonyms.py`.

## [0.5.3] - 2026-12-09

### Changed
- Composite GitHub Action (`action.yml`) now provisions CiteGate via `astral-sh/setup-uv@v5` with dependency caching and an isolated `${RUNNER_TEMP}/citegate-venv`, reducing CI startup overhead and avoiding global runner Python pollution.

## [0.5.2] - 2026-12-09

### Added
- CLI `-V` / `--version` flag (`citegate --version` prints `citegate 0.5.2` and exits `0`).
- Automated PyPI Trusted Publishing (OIDC) release verification for `citegate-eval`.

## [0.5.1] - 2026-12-09

### Fixed
- Refined clause-boundary splitting in `detect_negation_flip()` (`so`, `so that`, `sehingga`, `agar`, and prepositional `without`/`tanpa` tails) after replaying live DeepSeek and GLM outputs across `core_v1` and `agri_id_v1`, eliminating 2 real-world false positives (`agri-03` and `hop-02`) while preserving 100% detection on English and Indonesian polarity inversions.

### Added
- Re-verified live LLM evaluation artifact (`reports/llm_eval_v0.5.1_2026-12-09.json`) covering both `core_v1` (24 cases) and Indonesian agronomy `agri_id_v1` (8 cases) under `v0.5.1` guards.
- Published to PyPI under distribution name `citegate-eval` (`pip install citegate-eval`; CLI command and Python import remain `citegate`).

## [0.5.0] - 2026-12-09

### Added
- Composite GitHub Action (`action.yml`) enabling one-step PR release gates via `uses: sadisad/citegate@v0.5.0` with automatic `$GITHUB_STEP_SUMMARY` Markdown reports and configurable quality/latency/cost thresholds.
- PyPI OIDC Trusted Publishing workflow (`.github/workflows/publish.yml`) with pre-publish `ruff` + `mypy` + `pytest` + `twine check` validation.

## [0.4.0] - 2026-12-09

### Added
- Bilingual English and Indonesian number & attached SI-unit normalization in `extract_numbers()` (`100mm`, `15.65ms`, `1.500` vs `1,500`, `0,75` vs `0.75`).
- Clause-aware deterministic negation-flip detector (`detect_negation_flip()`, `has_negation()`) flagging `negation_mismatch` on English and Indonesian polarity inversions without LLM-as-a-judge calls.
- Dedicated guard test suite (`tests/test_v04_guards.py`) with 36 passing tests and 93%+ coverage.

## [0.3.0] - 2026-12-09

### Added
- Offline JSONL trace replay via `citegate gate --trace <file.jsonl>` supporting logged RAG traces and raw OpenAI Chat Completions JSONL exports.
- Markdown CI gate summary output (`--format markdown --summary-out`) for GitHub Actions PR comments and job summaries.
- Bilingual Indonesian agronomy dataset (`datasets/agri_id_v1.json`) and replay example (`examples/agri_id_v1_traces.jsonl`).

## [0.2.0] - 2026-12-08

### Added
- Selective abstention calibration and threshold sweep metrics across grounded, unanswerable, and conflict cases.
- Live OpenAI-compatible provider adapter (`citegate.providers`) with latency percentile and token tracking.

## [0.1.0] - 2026-12-08

### Added
- Initial deterministic RAG evaluation harness: inline `[chunk_id]` citation verification, numeric fidelity checks, selective abstention gate, and CLI (`citegate compare`, `citegate gate`).
