# ADR-0004: RoPE positions in pixel space, not latent indices

**Date**: 2026-12-10
**Status**: Accepted (2026-12-10) — recorded by reverse analysis; the decision was already in force

## Context

Video tokens are positioned for RoPE. The VAE compresses 8× temporally and 32×
spatially, and its first latent frame is causal: it covers one pixel frame, not
eight. Conditioning tokens (keyframes, references, generated slots) are appended
to the same sequence.

## Options

- **A. Use raw latent indices.**
- **B. Pixel-space interval midpoints with the causal fix, divided by fps.**
  Temporal: `midpoint(max(0, i*8 − 7), i*8 + 1) / fps`. Spatial: `h*32 + 16`,
  `w*32 + 16`. Audio: real-time seconds, `midpoint(max(0, (i−3)*4), max(0, (i−2)*4)) * 0.01`.
- **C. Positions normalized to `[0, 1]`.**

## Decision

**B.**

## Rationale

- It reproduces the upstream training distribution. Latent indices would rescale
  time by 8× and lose the causal asymmetry of the first frame.
- Appended conditioning tokens land on the same scale, so relative distances
  between generated and conditioning tokens stay meaningful.
- Dividing by fps keeps one clip geometry consistent across frame rates.

## Consequences

- Positions must be recomputed whenever the latent grid changes. Stage-2
  dimensions come from the upscaled shape, not from the requested height and
  width.
- The modality tiler's rule for keeping conditioning tokens depends on exact
  pixel-space interval extents.
- The formula encodes the upstream causal VAE. A different temporal compression
  would need a new formula.

## Compliance

- `ltx_core_mlx/utils/positions.py` (`compute_video_positions`,
  `compute_audio_positions`).
- CLAUDE.md, "Critical Rules" §5.
