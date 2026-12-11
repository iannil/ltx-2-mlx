# ADR-0002: Block streaming by mmap and one compiled shared block

**Date**: 2026-12-10
**Status**: Accepted (2026-12-10) — recorded by reverse analysis; the decision was already in force

## Context

The DiT has 48 transformer blocks. On a 32 GB Mac the resident transformer does
not fit at bf16. Upstream PyTorch streams blocks with pinned CPU memory and a GPU
pool over CUDA streams. The `--low-ram` path in this port is the equivalent.

## Options

- **A. Port upstream's pinned-memory + stream-pool design.**
- **B. Memory-map the safetensors file, bind each block's weights into a single
  shared block, compile that block with `mx.compile(shared, inputs=shared)`,
  `mx.eval` after every block, and set the MLX cache limit to 0.**
- **C. No streaming; rely on quantized packs only.**

## Decision

**B.**

## Rationale

- Apple Silicon has unified memory: mmap'd safetensors pages are evictable by
  the OS, so the upstream two-tier (pinned CPU / GPU pool) model has no
  counterpart here.
- One shared block keeps the compiled graph fixed; `inputs=shared` lets the
  weights be rebound without retracing.
- Per-block `mx.eval` bounds the live graph, which is also what keeps each Metal
  command buffer inside the macOS GPU watchdog window.

## Consequences

- The compiled block is not bit-identical to the eager block;
  `tests/test_block_streaming.py` compares the two with `atol = rtol = 1e-5`.
- `mx.compile` cannot trace `BatchedPerturbationConfig`, so STG /
  modality-isolation passes run the eager block.
- Bind-time LoRA fusion at a non-1.0 strength dequantizes and re-quantizes every
  linear on every bind, which is slow. At strength 1.0 the streamer swaps to a
  pre-fused checkpoint instead.
- `mx.set_cache_limit(0)` (`ltx_pipelines_mlx/_base.py:219`) changes allocator
  behaviour for the whole process while streaming is active.
- Streaming caps weight memory only. Activation memory (the O(N²) attention
  scores) is a separate problem, addressed by modality tiling.

## Compliance

- `ltx_core_mlx/loader/block_streaming.py` (`BlockStreamer`, `StreamingLTXModel`).
- `tests/test_block_streaming.py`.
