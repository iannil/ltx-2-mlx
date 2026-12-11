# ADR-0001: Load pre-converted weights only — no weight conversion in this package

**Date**: 2026-12-10
**Status**: Accepted (2026-12-10) — recorded by reverse analysis; the decision was already in force

## Context

LTX-2 upstream weights are PyTorch tensors. MLX expects different layouts for
convolution weights (Conv1d `(O, I, K)` → `(O, K, I)`, Conv2d / Conv3d likewise)
and its own quantization format. Converted packs are produced by
[mlx-forge](https://github.com/dgrauet/mlx-forge) and published on HuggingFace
(`dgrauet/ltx-2.3-mlx*`, `dgrauet/ltx-2.5-mlx*`).

## Options

- **A. Convert at load time.** Ship a converter inside `ltx-core-mlx` and accept
  PyTorch-layout files.
- **B. Convert offline in a separate tool; only load here.**
- **C. Convert in a build step inside this repository.**

## Decision

**B.** This package only loads MLX-layout safetensors. A pack that contains
PyTorch-layout tensors is fixed in mlx-forge, not worked around here.

## Rationale

- Conversion is a one-time, offline, independently testable operation; folding
  it into the load path would put it on every run's critical path.
- It keeps PyTorch out of the dependency set. The default test suite runs
  without torch; only the `tests/parity_*_reference.py` harnesses need it, in a
  disposable environment.
- Packs become versioned artifacts that can be checksummed and shared.

## Consequences

- The loaders depend on mlx-forge's layout and file-naming conventions (see
  `CONTEXT.md` §权重文件契约). A convention change breaks loading here.
- Quantization parameters are derived from tensor shapes
  (`ltx_core_mlx/utils/weights.py::derive_quant_params`) rather than declared,
  so any bit width / group size loads as long as the packing is self-consistent.
- The 2.3 / 2.5 split is carried by the pack (`embedded_config.json`), not by a
  flag.

## Compliance

- No conversion code under `packages/`.
- `validate_config_matches_weights` (`ltx_core_mlx/utils/weights.py:114`) refuses
  a 2.5-shaped checkpoint under a 2.3 config.
