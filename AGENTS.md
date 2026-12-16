# AGENTS.md — CiteGate (`citegate-eval`)

Deterministic, model-free RAG & LLM evaluation harness published on PyPI (`citegate-eval`) and as a composite GitHub Action (`action.yml`).

## Core invariants

- **Zero LLM-as-a-judge & minimal deps**: keep runtime dependencies restricted to Pydantic + Python stdlib so evaluation stays reproducible, zero-cost, and offline-capable.
- **Fail-closed CLI contract**: `citegate gate` exits `0` on PASS and `2` on gate violations; never silently downgrade a missing citation, ungrounded number, or negation flip to PASS.
- **Verifier precision**: `src/citegate/verifier.py` handles EN/ID number formats (`1.500` vs `1,500`, `0,75`, attached SI units) and clause-aware negation flips (`_CLAUSE_SPLIT` including `so that`/`sehingga`/`agar`/`without`/`tanpa`). Add regression tests in `tests/` for every edge case.
- **Composite GitHub Action**: `action.yml` installs CiteGate via cached `uv` into an isolated venv; verify action behavior and pin version tags cleanly on release.
- **Release & downstream sync**: tagging a release triggers `.github/workflows/publish.yml` (PyPI OIDC Trusted Publishing). After bumping a release version, sync version references and verifier parity in the portfolio sandbox (`zulfikarirsyad.my.id`) and GitHub profile README.

## Verification

Run `pytest`, `ruff`, and `mypy` cleanly before pushing or tagging; merge PRs only after `.github/workflows/ci.yml` passes across Python 3.11 and 3.12 without `--admin`.
