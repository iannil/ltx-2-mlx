# ADR-0003: Pre-1.0 versioning — the `0.y` segment is the major version

**Date**: 2026-12-10
**Status**: Accepted (2026-12-10) — recorded by reverse analysis; the decision was already in force

## Context

The project is pre-1.0 (currently 0.18.0). Consumers need to know which bumps
can break them. `release-please-config.json` sets `bump-minor-pre-major` and
`bump-patch-for-minor-pre-major` to true.

## Options

- **A. No policy.** Every `0.x` release may break anything.
- **B. `0.y` = breaking, `0.z` = additive or fix.**
- **C. Declare 1.0 now.**

## Decision

**B.**

## Rationale

- It gives downstream a mechanical rule without claiming a stability the project
  has not earned.
- It maps onto conventional commits, which CI already enforces on PR titles:
  `feat!:` / `fix!:` → `y`, `feat:` / `fix:` → `z`.

## Consequences

- Default-value changes, removals and signature changes are `y` bumps. A
  breaking change that is not marked with `!` in its commit is released as a
  patch, so the rule depends on commit discipline.
- Version coherence across the four `pyproject.toml` files is maintained by
  release-please `extra-files`. `scripts/validate_versions.py` exists but is not
  wired into CI.
- Maturity tiers (`docs/PIPELINE_MATURITY.md`) are a second, orthogonal axis: an
  Experimental pipeline may shift on a `z` bump.

## Compliance

- `commitlint.config.mjs`, checked locally by the pre-commit `commit-msg` hook. The `commitlint` CI job in `.github/workflows/ci.yml` was removed on 2026-12-11.
- The `CHANGELOG.md` preamble stated the policy; the file was removed on 2026-12-11.
