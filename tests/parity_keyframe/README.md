# Keyframe parity tests (MLX vs upstream PT)

Targeted PT-vs-MLX parity tests covering the keyframe pipeline code path,
used to localize the keyframe hold-cut-decay regression to the **VAE
decoder forward** (2026-05-06 investigation).

## Verdict

| Test  | Component                              | Result         |
|-------|----------------------------------------|----------------|
| A     | keyframe conditioning code             | bit-exact      |
| B     | sampler step (mask blend, Euler)       | bit-exact      |
| T1    | VAE encoder forward                    | 1 ULP bf16     |
| T2    | AdaLayerNormSingle (uniform + per-token) | a few ULPs fp32 |
| T5    | **VAE decoder forward**                | **RESOLVED — re-run 2026-12-10: max_abs 1.72e-5 fp32 (CPU)** |

> The T5 row was `DIVERGES (max 0.97, 57% rel)` until the re-run below. The 2026-05-06 finding
> was already fixed the same day (commit `6c38f1e`, `spatial_padding_mode` "reflect" → the
> config's "zeros"); this table was never updated. See "T5 re-run (2026-12-10): resolved".

## How to run

PT side (in upstream `Lightricks/LTX-2` checkout):

```bash
cd /Users/dgrauet/sandbox/ltx-reference
uv run python /Users/dgrauet/Work/mlx/ports/ltx-2-mlx/tests/parity_keyframe/dump_pt.py
uv run python /Users/dgrauet/Work/mlx/ports/ltx-2-mlx/tests/parity_keyframe/dump_pt_sampler.py
uv run python /Users/dgrauet/Work/mlx/ports/ltx-2-mlx/tests/parity_keyframe/T1_dump_pt_vae_encoder.py
uv run python /Users/dgrauet/Work/mlx/ports/ltx-2-mlx/tests/parity_keyframe/T2_dump_pt_adaln.py
uv run python /Users/dgrauet/Work/mlx/ports/ltx-2-mlx/tests/parity_keyframe/T5_dump_pt_vae_decoder.py
```

MLX side (in this repo):

```bash
uv run python tests/parity_keyframe/check_mlx.py
uv run python tests/parity_keyframe/check_mlx_sampler.py
uv run python tests/parity_keyframe/T1_check_mlx_vae_encoder.py
uv run python tests/parity_keyframe/T2_check_mlx_adaln.py
uv run python tests/parity_keyframe/T5_check_mlx_vae_decoder.py
```

A/B/T1/T2 print `ALL OK` (max_abs <= 5e-3). T5 also compares float32 accumulation on both
sides and prints `OK` (max_abs 1.72e-5 on the 2026-12-10 re-run); see
"T5 re-run (2026-12-10): resolved".

## Weight setup

PT and MLX share the same bf16 weights from
`dgrauet/ltx-2.3-mlx-q8/vae_{encoder,decoder}.safetensors` and
`dgrauet/ltx-2.3-mlx/transformer-dev.safetensors`. PT side strips the
MLX prefix and transposes Conv3d weights `(O, K_t, K_h, K_w, I)` ->
`(O, I, K_t, K_h, K_w)`. The full upstream
`Lightricks/LTX-2/ltx-2.3-22b-dev.safetensors` is also cached but
unused by these tests (would be needed for a full LTXModel forward
parity, see `T3` placeholder TBD).

## Per-frame divergence in T5 (current MLX decoder)

Cumulative temporal error pattern — each frame slightly worse than
the previous, suggesting something in the temporal processing chain
(causal padding, frame-trim after pixel_shuffle_3d, channel
ordering in DepthToSpaceUpsample, or PixelNorm timing).

```
frame 0: diff=0.014
frame 1: diff=0.001
frame 2: diff=0.016
frame 3: diff=0.025
frame 4: diff=0.035
frame 5: diff=0.035
frame 6: diff=0.048
frame 7: diff=0.049
frame 8: diff=0.048
```

This explains why T2V works (smooth latents -> per-frame diff
invisible) but keyframe breaks (sharp latent boundary at frame 3->4
amplifies into a visible cut at pixel 24-25).

## T5 re-run (2026-12-10): resolved

The 2026-05-06 divergence **does not reproduce** on current `main`. Re-run end to end
(fresh PT golden, fresh MLX forward, same shared weights, same seeded latent).

**Environment.** Apple M5 Max, macOS 27.0.1, MLX 0.32.2, Python 3.11.15.
PT side: torch 2.15.0 (CPU) + upstream `Lightricks/LTX-2` @ `c3a7efb` (2026-11-24, `ltx-core` 1.6.3).
Weights: `dgrauet/ltx-2.3-mlx-q8` rev `03da129b`, `vae_decoder.safetensors` (bf16).
Latent: the script's fixed `np.random.default_rng(42)` draw, `(1, 128, 2, 4, 4)`.
MLX ran with `mx.set_default_device(mx.cpu)` so the host's GPU kernel divergence (G28) cannot
contaminate the comparison; the GPU rows are environment annotation only.

| MLX weights | device | max_abs | rel | 5e-3 gate |
|---|---|---|---|---|
| float32 | **CPU** | **1.72e-5** | **0.0010 %** | **OK** |
| bf16 (as stored) | CPU | 2.37e-2 | 1.40 % | FAIL (dtype artifact, below) |
| float32 | GPU | 6.00e-3 | 0.36 % | FAIL (G28 kernel noise) |
| bf16 (as stored) | GPU | 5.48e-2 | 3.24 % | FAIL |

Per-frame max_abs in the float32/CPU run is flat (1.13e-5, 1.19e-5, 1.12e-5, 1.49e-5, 1.56e-5,
1.70e-5, 1.72e-5, 1.45e-5, 1.53e-5 for frames 0-8): no cumulative temporal error, which was the
signature of the original bug.

**Root cause (historical).** Commit `6c38f1e` (2026-05-06) — `VideoDecoder` hardcoded
`spatial_padding_mode="reflect"` while the pack's `embedded_config.json` specifies `"zeros"`.
Fixed the same day the divergence was recorded; the verdict table above was simply not updated.

**Harness caveat: why the script once printed FAIL.** Up to 2026-12-10 `T5_check_mlx_vae_decoder.py`
ran MLX with the file's **bf16** weights, while `T5_dump_pt_vae_decoder.py` converts them to
**float32** (`.to(torch.float32)`) before the PT forward. That comparison is bf16 accumulation vs
float32 accumulation, whose floor is ~2.4e-2 — above the 5e-3 gate — so the script printed `FAIL`
even though the implementations agree. The MLX side now casts the weights to float32 before the
forward (values are exact; only accumulation precision changes), matching the PT side, and runs
on the CPU device by default (`LTX_T5_DEVICE=gpu` annotates the GPU rows) so a host GPU's kernel
divergence cannot fail the gate; the bf16 row in the re-run table stays as dtype annotation.

**Upstream drift since the pin (`checkout`, now unreachable).** On current upstream `VideoDecoder`
is a `Protocol`; the conv decoder is `ConvVideoDecoder`
(`ltx_core.model.video_vae.conv_video_decoder`). The PT dump scripts must import that instead.
Everything else still lines up: constructor kwargs, the `vae_decoder.` prefix strip, the
Conv3d `(O, K_t, K_h, K_w, I) -> (O, I, K_t, K_h, K_w)` transpose, `decode_noise_scale = 0.0`,
and the `per_channel_statistics.mean/std -> mean-of-means/std-of-means` rename — `load_state_dict`
reports 0 missing / 0 unexpected. The pack's `timestep_conditioning` is `false`, so no AdaLN or
noise enters the forward.

