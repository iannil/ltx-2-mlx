"""Hypothesis property-based tests derived from every historical bug class in ltx-2-mlx.

Each property test generalizes a documented bugfix (from git history, regression
tests, and CLAUDE.md) into a universal invariant checked across generated inputs.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from ltx_core_mlx.components.guiders import MultiModalGuider, MultiModalGuiderParams
from ltx_core_mlx.components.modality_tiling import DimensionTilingConfig, TileCountConfig, VideoModalityTiler
from ltx_core_mlx.components.patchifiers import AudioPatchifier, snap_output_dimensions
from ltx_core_mlx.conditioning.prompt_relay import build_relay_mask
from ltx_core_mlx.conditioning.types.latent_cond import LatentState, apply_denoise_mask, noise_latent_state
from ltx_core_mlx.hdr import Primaries, to_hdr_linear
from ltx_core_mlx.loader.lora_adapters import attach_loras
from ltx_core_mlx.loader.primitives import LoraStateDictWithStrength, StateDict
from ltx_core_mlx.model.transformer.attention import Attention
from ltx_core_mlx.model.transformer.modality import Modality
from ltx_core_mlx.model.transformer.model import LTXModelConfig, prepare_self_attention_mask
from ltx_core_mlx.model.video_vae.tiling import split_by_count
from ltx_core_mlx.model.video_vae.video_vae import _compute_decode_tiling, estimate_decode_peak_bytes
from ltx_core_mlx.text_encoders.gemma.encoders.base_encoder import GemmaLanguageModel
from ltx_core_mlx.utils.positions import compute_audio_token_count
from ltx_core_mlx.utils.weights import derive_quant_params
from ltx_pipelines_mlx._base import BasePipeline
from ltx_pipelines_mlx.cli import _parse_auto_duration
from ltx_pipelines_mlx.lipdub import patchify_lipdub_audio_reference_latent
from ltx_pipelines_mlx.retake import audio_window_tokens
from ltx_pipelines_mlx.utils.args import image_conditioning_input, resolve_frame_indices
from ltx_pipelines_mlx.utils.blocks import snap_num_frames
from ltx_pipelines_mlx.utils.constants import detect_params
from ltx_pipelines_mlx.utils.samplers import _compute_per_token_timesteps
from ltx_pipelines_mlx.utils.watchdog import watchdog_hint
from tests.conftest import q8_snapshot_dirs

# ---------------------------------------------------------------------------
# 1. Core / Math / Shapes
# ---------------------------------------------------------------------------


@settings(max_examples=50, deadline=None)
@given(n=st.integers(min_value=1, max_value=2000), fps=st.floats(min_value=1.0, max_value=120.0))
def test_prop_snap_num_frames_causal_grid(n: int, fps: float) -> None:
    """Bug 1.7 (#177): Off-grid num_frames caused audio to outlast decoded video."""
    s = snap_num_frames(n)
    assert 1 <= s <= n
    assert (s - 1) % 8 == 0
    assert n - s < 8
    assert snap_num_frames(s) == s  # idempotent
    assert compute_audio_token_count(s, fps) >= 0


@settings(max_examples=50, deadline=None)
@given(
    h=st.integers(min_value=1, max_value=4096),
    w=st.integers(min_value=1, max_value=4096),
    two_stage=st.booleans(),
)
def test_prop_snap_output_dimensions_mult64(h: int, w: int, two_stage: bool) -> None:
    """Bug 1.6: Two-stage half-res dims crashed VAE space_to_depth on non-mult-64 targets."""
    g = 64 if two_stage else 32
    sh, sw = snap_output_dimensions(h, w, two_stage=two_stage)
    assert sh >= g and sw >= g
    assert sh % g == 0 and sw % g == 0
    if two_stage:
        assert (sh // 2) % 32 == 0 and (sw // 2) % 32 == 0
    if h >= g:
        assert sh <= h
    if w >= g:
        assert sw <= w
    assert snap_output_dimensions(sh, sw, two_stage=two_stage) == (sh, sw)


@settings(max_examples=30, deadline=None)
@given(
    vals=st.lists(
        st.floats(min_value=-0.5, max_value=1.2, allow_nan=False, allow_infinity=False), min_size=12, max_size=12
    ),
    primaries=st.sampled_from(list(Primaries)),
)
def test_prop_hdr_sub_black_ap1_clamp(vals: list[float], primaries: Primaries) -> None:
    """Bug 1.5 (upstream v1.6.1): Sub-black ACEScct undershoot leaked across channels."""
    arr = np.array(vals, dtype=np.float32).reshape(2, 2, 3)
    out = to_hdr_linear(arr, out_primaries=primaries)
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0.0)
    # Replacing sub-toe negative values (< 0.0) with another deeper negative must not leak
    arr_deeper = np.where(arr < 0.0, arr - 1.0, arr)
    out_deeper = to_hdr_linear(arr_deeper, out_primaries=primaries)
    np.testing.assert_allclose(out, out_deeper, atol=1e-6)


@settings(max_examples=25, deadline=None)
@given(
    n=st.integers(min_value=2, max_value=8),
    seed=st.integers(min_value=0, max_value=10_000),
    zero_col=st.integers(min_value=0, max_value=7),
)
def test_prop_self_attention_mask_zero_weight_blocks_value(n: int, seed: int, zero_col: int) -> None:
    """Bug 1.2: Raw [0, 1] mask passed to additive SDPA failed to block zero-weight tokens."""
    zero_col = zero_col % n
    rng = np.random.default_rng(seed)
    w = rng.uniform(0.1, 1.0, size=(1, n, n)).astype(np.float32)
    w[:, :, zero_col] = 0.0
    # Ensure every row has at least one nonzero key
    other = (zero_col + 1) % n
    w[:, :, other] = 1.0

    q = mx.array(rng.normal(size=(1, 1, n, 8)).astype(np.float32))
    k = mx.array(rng.normal(size=(1, 1, n, 8)).astype(np.float32))
    v1_np = rng.normal(size=(1, 1, n, 8)).astype(np.float32)
    v2_np = v1_np.copy()
    v2_np[:, :, zero_col, :] += 1000.0  # huge perturbation on masked-out key

    mask = prepare_self_attention_mask(mx.array(w), mx.float32)
    out1 = mx.fast.scaled_dot_product_attention(q, k, mx.array(v1_np), scale=8**-0.5, mask=mask)
    out2 = mx.fast.scaled_dot_product_attention(q, k, mx.array(v2_np), scale=8**-0.5, mask=mask)
    mx.eval(out1, out2)
    assert bool(mx.all(mx.isfinite(out1)))
    np.testing.assert_allclose(np.array(out1), np.array(out2), atol=1e-4)


@settings(max_examples=20, deadline=None)
@given(
    mask_bits=st.lists(st.integers(min_value=0, max_value=1), min_size=2, max_size=4),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_stg_gated_attention_bypass_ignores_gate(mask_bits: list[int], seed: int) -> None:
    """Bug 1.3 (upstream v1.6.0): Per-head gate was applied to STG-bypassed rows."""
    mx.random.seed(seed)
    B = len(mask_bits)
    attn = Attention(query_dim=16, num_heads=2, head_dim=8, apply_gated_attention=True)
    # Give gate non-zero weights so 2*sigmoid(gate) != 1
    attn.to_gate_logits.weight = mx.ones_like(attn.to_gate_logits.weight) * 3.0
    if hasattr(attn.to_gate_logits, "bias") and attn.to_gate_logits.bias is not None:
        attn.to_gate_logits.bias = mx.ones_like(attn.to_gate_logits.bias) * 2.0

    x = mx.random.normal((B, 4, 16))
    pmask = mx.array(mask_bits, dtype=mx.float32).reshape(B, 1, 1, 1)
    out = attn(x, perturbation_mask=pmask)
    raw_bypass = attn.to_out(attn.to_v(x))
    mx.eval(out, raw_bypass)

    for b, bit in enumerate(mask_bits):
        if bit == 0:
            np.testing.assert_allclose(np.array(out[b]), np.array(raw_bypass[b]), atol=1e-5)


# ---------------------------------------------------------------------------
# 2. Diffusion / Sampling / Conditioning
# ---------------------------------------------------------------------------


@settings(max_examples=25, deadline=None)
@given(
    n=st.integers(min_value=4, max_value=16),
    scale=st.floats(min_value=2.0, max_value=50.0),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_guidance_rescale_ignores_preserved_tokens(n: int, scale: float, seed: int) -> None:
    """Bug 2.2 (upstream v1.6.0): Guidance rescale std was skewed by preserved (mask==0) tokens."""
    rng = np.random.default_rng(seed)
    cond_np = rng.normal(size=(1, n, 8)).astype(np.float32)
    uncond_np = rng.normal(size=(1, n, 8)).astype(np.float32)
    mask_np = np.ones((1, n, 1), dtype=np.float32)
    mask_np[:, : n // 2, :] = 0.0  # first half preserved

    cond_pert = cond_np.copy()
    uncond_pert = uncond_np.copy()
    cond_pert[:, : n // 2, :] *= scale
    uncond_pert[:, : n // 2, :] *= scale

    guider = MultiModalGuider(MultiModalGuiderParams(cfg_scale=3.0, rescale_scale=0.7))
    out1 = guider.calculate(mx.array(cond_np), mx.array(uncond_np), 0.0, 0.0, denoise_mask=mx.array(mask_np))
    out2 = guider.calculate(mx.array(cond_pert), mx.array(uncond_pert), 0.0, 0.0, denoise_mask=mx.array(mask_np))
    mx.eval(out1, out2)

    # Denoised half must be completely unaffected by arbitrary scaling of preserved tokens
    np.testing.assert_allclose(np.array(out1)[:, n // 2 :, :], np.array(out2)[:, n // 2 :, :], atol=1e-5)


@settings(max_examples=25, deadline=None)
@given(
    n=st.integers(min_value=2, max_value=16),
    sigma=st.floats(min_value=0.0, max_value=1.0),
    frozen=st.booleans(),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_denoise_mask_and_frozen_invariants(n: int, sigma: float, frozen: bool, seed: int) -> None:
    """Bugs 2.1 & 2.3: Preserved (mask==0) and frozen tokens stay clean with timestep==0."""
    rng = np.random.default_rng(seed)
    clean = mx.array(rng.normal(size=(1, n, 4)).astype(np.float32))
    x0 = mx.array(rng.normal(size=(1, n, 4)).astype(np.float32))
    mask_np = rng.choice([0.0, 1.0], size=(1, n, 1)).astype(np.float32)
    mask_np[:, 0, :] = 0.0
    mask = mx.array(mask_np)

    blended = apply_denoise_mask(x0, clean, mask)
    state = LatentState(latent=clean, clean_latent=clean, denoise_mask=mask, positions=None, frozen=frozen)
    noised = noise_latent_state(state, sigma, seed)
    effective_sigma = 0.0 if frozen else sigma
    ts = _compute_per_token_timesteps(effective_sigma, mask)
    mx.eval(blended, noised.latent, ts)

    for i in range(n):
        if mask_np[0, i, 0] == 0.0:
            np.testing.assert_array_equal(np.array(blended[0, i]), np.array(clean[0, i]))
            np.testing.assert_array_equal(np.array(noised.latent[0, i]), np.array(clean[0, i]))
            assert float(ts[0, i]) == 0.0
        if frozen:
            assert float(ts[0, i]) == 0.0


@settings(max_examples=25, deadline=None)
@given(
    seg_lens=st.lists(st.integers(min_value=1, max_value=6), min_size=1, max_size=4),
    eps=st.floats(min_value=1e-4, max_value=0.999),
)
def test_prop_prompt_relay_valid_segments_have_zero_anchor(seg_lens: list[int], eps: float) -> None:
    """Bug 2.5 (PR #61): Prompt relay must have finite <=0 bias and exact 0.0 floored-midpoint anchor."""
    num_frames = sum(seg_lens)
    tpf = 2
    # Reserve first 2 tokens as global, then 2 tokens per segment
    ranges = [(2 + 2 * i, 4 + 2 * i) for i in range(len(seg_lens))]
    nk = 2 + 2 * len(seg_lens)
    mask = build_relay_mask(
        token_ranges=ranges,
        segment_lengths=seg_lens,
        num_video_tokens=num_frames * tpf,
        tokens_per_frame=tpf,
        latent_frames=num_frames,
        num_text_tokens=nk,
        epsilon=eps,
        dtype=mx.float32,
    )
    arr = np.array(mask)
    assert np.all(np.isfinite(arr))
    assert np.all(arr <= 0.0)
    cursor = 0
    for seg_len, (t_start, t_end) in zip(seg_lens, ranges):
        # At least one frame inside [cursor, cursor + seg_len) must have exact 0.0 bias (floored/ceiled midpoint)
        seg_slice = arr[0, 0, cursor * tpf : (cursor + seg_len) * tpf, t_start:t_end]
        assert float(np.max(seg_slice)) == 0.0
        cursor += seg_len


@settings(max_examples=25, deadline=None)
@given(bad_eps=st.one_of(st.floats(max_value=0.0, allow_nan=False), st.floats(min_value=1.0, allow_nan=False)))
def test_prop_prompt_relay_rejects_bad_epsilon(bad_eps: float) -> None:
    """Bug 2.5: Out-of-range epsilon (<= 0 or >= 1) must raise ValueError."""
    with pytest.raises(ValueError):
        build_relay_mask(
            token_ranges=[(2, 4), (4, 6)],
            segment_lengths=[2, 2],
            num_video_tokens=8,
            tokens_per_frame=2,
            latent_frames=4,
            num_text_tokens=6,
            epsilon=bad_eps,
        )


@settings(max_examples=40, deadline=None)
@given(
    f_lat=st.integers(min_value=2, max_value=20),
    fps=st.sampled_from([16.0, 24.0, 25.0, 30.0]),
    s_frac=st.floats(min_value=0.0, max_value=0.9),
    e_frac=st.floats(min_value=0.1, max_value=1.0),
)
def test_prop_retake_audio_window_exact_overlap(f_lat: int, fps: float, s_frac: float, e_frac: float) -> None:
    """Bug 2.6: Retake audio window must match exact causal interval overlap."""
    s = int(s_frac * (f_lat - 1))
    e = max(s + 1, min(f_lat, int(e_frac * f_lat)))
    num_frames = 8 * f_lat - 7
    num_audio = compute_audio_token_count(num_frames, fps)
    lo, hi = audio_window_tokens(s, e, num_audio, fps)
    assert 0 <= lo <= hi <= num_audio

    t0 = max(0, 8 * s - 7) / fps
    t1 = max(0, 8 * e - 7) / fps
    expected = [i for i in range(num_audio) if max(0, 4 * i + 1) * 0.01 > t0 and max(0, 4 * i - 3) * 0.01 < t1]
    if expected:
        assert (lo, hi) == (expected[0], expected[-1] + 1)
    else:
        assert lo == hi

    # Full clip covers all audio tokens
    assert audio_window_tokens(0, f_lat, num_audio, fps) == (0, num_audio)


@settings(max_examples=30, deadline=None)
@given(
    k=st.integers(min_value=1, max_value=30),
    guide_idx=st.integers(min_value=-50, max_value=300),
    oob_offset=st.integers(min_value=0, max_value=50),
)
def test_prop_resolve_frame_indices_last_and_oob_replace(k: int, guide_idx: int, oob_offset: int) -> None:
    """Bug 2.7 (upstream v1.6.2): 'last' resolves to num_frames-1; guide passes any int; OOB replace raises."""
    num_frames = 8 * k + 1
    imgs = [
        image_conditioning_input("a.png", frame_idx=None, strength=1.0, binding_mode="guide"),
        image_conditioning_input("b.png", frame_idx=guide_idx, strength=1.0, binding_mode="guide"),
    ]
    resolved = resolve_frame_indices(imgs, num_frames)
    assert resolved[0].frame_idx == num_frames - 1
    assert resolved[1].frame_idx == guide_idx

    # OOB replace on valid 1+8k grid index >= num_frames must be rejected by resolve_frame_indices
    oob_hi_idx = num_frames + 8 * (oob_offset + 1)
    oob_hi = image_conditioning_input("c.png", frame_idx=oob_hi_idx, strength=1.0, binding_mode="replace")
    with pytest.raises(ValueError):
        resolve_frame_indices([oob_hi], num_frames)

    with pytest.raises(ValueError):
        image_conditioning_input("d.png", frame_idx=-1 - oob_offset, strength=1.0, binding_mode="replace")


@settings(max_examples=20, deadline=None)
@given(ref_frames=st.integers(min_value=1, max_value=24))
def test_prop_lipdub_audio_reference_negative_positions(ref_frames: int) -> None:
    """Bug 2.8 (#174): LipDub audio reference positions sit in negative time ending at -0.04."""
    vae_lat = mx.zeros((1, 8, ref_frames, 16), dtype=mx.float32)
    tokens, positions = patchify_lipdub_audio_reference_latent(vae_lat, AudioPatchifier(), negative_positions=True)
    mx.eval(tokens, positions)
    assert tokens.shape == (1, ref_frames, 128)
    pos_np = np.array(positions)
    # All timestamps strictly negative, strictly increasing with ref_frames
    assert np.all(pos_np < 0.0)
    assert float(pos_np[0, -1, 0]) <= -0.04 + 1e-4


# ---------------------------------------------------------------------------
# 3. VAE / Tiling / Media
# ---------------------------------------------------------------------------


@settings(max_examples=30, deadline=None)
@given(
    f=st.integers(min_value=1, max_value=16),
    h=st.integers(min_value=4, max_value=32),
    w=st.integers(min_value=4, max_value=32),
    budget_mb=st.integers(min_value=64, max_value=16_000),
)
def test_prop_decode_tiling_budget_and_monotonicity(f: int, h: int, w: int, budget_mb: int) -> None:
    """Bug 3.1 (#142): Conv VAE decode tiling returns None iff untiled fits budget; F<=2 never temporal-tiled."""
    shape = (1, 128, f, h, w)
    budget = budget_mb * 1024 * 1024
    peak = estimate_decode_peak_bytes(shape, None)
    peak_larger = estimate_decode_peak_bytes((1, 128, f + 1, h, w), None)
    assert peak_larger >= peak

    cfg = _compute_decode_tiling(shape, budget_bytes=budget)
    if peak <= budget:
        assert cfg is None
    else:
        assert cfg is not None
        if f <= 2:
            assert cfg.temporal_config is None


@settings(max_examples=25, deadline=None)
@given(
    dim=st.integers(min_value=8, max_value=24),
    num_tiles=st.integers(min_value=2, max_value=4),
    overlap=st.integers(min_value=1, max_value=3),
)
def test_prop_split_by_count_partition_of_unity_when_two_tile_bound_holds(
    dim: int, num_tiles: int, overlap: int
) -> None:
    """Bug 3.3: split_by_count maintains exact partition of unity when tile_size >= 2*overlap."""
    tile_size = (dim + (num_tiles - 1) * overlap) // num_tiles
    assume(tile_size > overlap and (num_tiles < 3 or tile_size >= 2 * overlap))
    ivs = split_by_count(num_tiles, overlap=overlap)(dim)
    from ltx_core_mlx.model.video_vae.tiling import compute_trapezoidal_mask_1d

    weights = np.zeros(dim, dtype=np.float64)
    for s, e, lr, rr in zip(ivs.starts, ivs.ends, ivs.left_ramps, ivs.right_ramps):
        weights[s:e] += np.array(compute_trapezoidal_mask_1d(e - s, lr, rr, False))
    np.testing.assert_allclose(weights, np.ones(dim), atol=1e-5)


@settings(max_examples=20, deadline=None)
@given(num_tiles=st.integers(min_value=2, max_value=6), overlap=st.integers(min_value=4, max_value=12))
def test_prop_split_by_count_rejects_tile_le_overlap(num_tiles: int, overlap: int) -> None:
    """Bug 3.3: split_by_count must raise ValueError when tile_size <= overlap."""
    with pytest.raises(ValueError):
        split_by_count(num_tiles, overlap=overlap)(overlap)


@settings(max_examples=20, deadline=None)
@given(
    major=st.integers(min_value=2, max_value=3),
    minor=st.integers(min_value=0, max_value=9),
)
def test_prop_detect_params_crf_by_generation(major: int, minor: int) -> None:
    """Bugs 3.7 & 6.3 (#185): LTX-2.4+ uses CRF 18; older versions use CRF 33."""
    with patch("ltx_pipelines_mlx.utils.constants.detect_model_version", return_value=(major, minor)):
        p = detect_params(Path("dummy.safetensors"))
    if (major, minor) >= (2, 4):
        assert p.default_image_crf == 18
    else:
        assert p.default_image_crf == 33


# ---------------------------------------------------------------------------
# 4. Pipelines / CLI / Discovery
# ---------------------------------------------------------------------------


@settings(max_examples=40, deadline=None)
@given(
    a=st.floats(min_value=0.1, max_value=30.0, allow_nan=False, allow_infinity=False),
    b=st.floats(min_value=0.1, max_value=30.0, allow_nan=False, allow_infinity=False),
)
def test_prop_auto_duration_rejects_inverted_bounds(a: float, b: float) -> None:
    """Bug 4.8: --auto-duration MIN:MAX must reject MIN > MAX."""
    spec = f"{a:.2f}:{b:.2f}"
    a_r, b_r = round(a, 2), round(b, 2)
    if a_r <= b_r:
        parsed = _parse_auto_duration(spec)
        assert parsed.min_seconds == pytest.approx(a_r)
        assert parsed.max_seconds == pytest.approx(b_r)
    else:
        with pytest.raises(argparse.ArgumentTypeError):
            _parse_auto_duration(spec)


@settings(max_examples=30, deadline=None)
@given(msg=st.text(min_size=0, max_size=80), inject_sig=st.booleans())
def test_prop_watchdog_hint_detection_and_env_purity(msg: str, inject_sig: bool) -> None:
    """Bug 4.5 (#75): watchdog_hint detects Metal watchdog errors without mutating os.environ."""
    env_before = dict(os.environ)
    sig = "kIOGPUCommandBufferCallbackErrorImpactingInteractivity"
    full_msg = f"{msg} {sig}" if inject_sig else msg.replace(sig, "")
    hint = watchdog_hint(RuntimeError(full_msg))
    assert dict(os.environ) == env_before
    if inject_sig:
        assert hint is not None and "AGX_RELAX_CDM_CTXSTORE_TIMEOUT" in hint
    else:
        if "ImpactingInteractivity" not in full_msg and "MTLCommandBuffer" not in full_msg:
            assert hint is None


@settings(max_examples=30, deadline=None)
@given(
    existing_limit=st.integers(min_value=0, max_value=64 * 1024**3),
    mem_gb=st.integers(min_value=8, max_value=128),
)
def test_prop_metal_headroom_monotonic_cap(existing_limit: int, mem_gb: int) -> None:
    """Bug 4.3 (#79): _ensure_metal_headroom must never raise an existing lower cache limit (e.g. 0)."""
    mem_bytes = mem_gb * 1024**3
    recorded: list[int] = []
    with (
        patch.object(mx, "device_info", return_value={"memory_size": mem_bytes}),
        patch.object(mx, "set_cache_limit", side_effect=lambda v: (recorded.append(v), existing_limit)[1]),
    ):
        GemmaLanguageModel._ensure_metal_headroom()
    cap = int(mem_bytes * 0.9)
    # First call sets cap and returns previous limit; if previous < cap, restores previous
    if existing_limit < cap:
        assert recorded[-1] == existing_limit
    else:
        assert recorded[-1] == cap


@settings(max_examples=20, deadline=None)
@given(
    accounts=st.lists(
        st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=8),
        min_size=1,
        max_size=4,
        unique=True,
    )
)
def test_prop_q8_pack_discovery_account_agnostic(accounts: list[str], tmp_path_factory: pytest.TempPathFactory) -> None:
    """Bug 4.9 (commit 69753ac): 2.3 q8 pack discovery finds cached packs under any HF account."""
    hub = tmp_path_factory.mktemp("hf_hub")
    expected_snaps = set()
    for acct in accounts:
        snaps_dir = hub / f"models--{acct}--ltx-2.3-mlx-q8" / "snapshots"
        (snaps_dir / "rev1").mkdir(parents=True)
        expected_snaps.add(snaps_dir)

    found = set(q8_snapshot_dirs(hub, {}))
    assert expected_snaps.issubset(found)


# ---------------------------------------------------------------------------
# 5. Weight Loading / LoRA
# ---------------------------------------------------------------------------


@settings(max_examples=40, deadline=None)
@given(
    bits=st.sampled_from([2, 4, 8]),
    group_size=st.sampled_from([32, 64, 128]),
    groups=st.integers(min_value=1, max_value=32),
)
def test_prop_derive_quant_params_roundtrip(bits: int, group_size: int, groups: int) -> None:
    """Bug 5.2: derive_quant_params must recover exact (bits, group_size), not hardcode g=64."""
    in_features = group_size * groups
    packed_cols = (in_features * bits) // 32
    scales_cols = in_features // group_size
    got_bits, got_gs = derive_quant_params(in_features, packed_cols, scales_cols)
    assert (got_bits, got_gs) == (bits, group_size)


@settings(max_examples=30, deadline=None)
@given(
    mult=st.floats(min_value=0.1, max_value=10_000.0, allow_nan=False, allow_infinity=False),
    nested=st.booleans(),
)
def test_prop_model_config_av_ca_timestep_scale_multiplier(mult: float, nested: bool) -> None:
    """Bug 5.1 (#37): av_ca_timestep_scale_multiplier must be read from checkpoint config (not stuck at 1.0)."""
    raw = {"av_ca_timestep_scale_multiplier": mult}
    cfg_dict = {"transformer": raw} if nested else raw
    cfg = LTXModelConfig.from_checkpoint_config(cfg_dict)
    assert cfg.av_ca_timestep_scale_multiplier == pytest.approx(mult)


@settings(max_examples=20, deadline=None)
@given(
    has_single=st.booleans(),
    has_v1=st.booleans(),
    has_v2=st.booleans(),
    has_unversioned=st.booleans(),
)
def test_prop_resolve_distilled_transformer_precedence(
    has_single: bool,
    has_v1: bool,
    has_v2: bool,
    has_unversioned: bool,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Bug 5.8 (#211): Distilled transformer resolution obeys strict precedence."""
    d = tmp_path_factory.mktemp("pack")
    if has_single:
        (d / "transformer.safetensors").write_bytes(b"")
    if has_v1:
        (d / "transformer-distilled-1.0.safetensors").write_bytes(b"")
    if has_v2:
        (d / "transformer-distilled-2.0.safetensors").write_bytes(b"")
    if has_unversioned:
        (d / "transformer-distilled.safetensors").write_bytes(b"")

    resolved = BasePipeline._resolve_distilled_transformer(d)
    if has_single:
        assert resolved == d / "transformer.safetensors"
    elif has_v2:
        assert resolved == d / "transformer-distilled-2.0.safetensors"
    elif has_v1:
        assert resolved == d / "transformer-distilled-1.0.safetensors"
    else:
        assert resolved == d / "transformer-distilled.safetensors"


@settings(max_examples=15, deadline=None)
@given(
    strength=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_unfused_lora_exact_dense_math_and_detach(strength: float, seed: int) -> None:
    """Bug 5.7: Unfused LoRA adapters avoid re-quantization error and detach cleanly."""
    mx.random.seed(seed)

    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(64, 32, bias=False)

        def __call__(self, x: mx.array) -> mx.array:
            return self.proj(x)

    model = TinyModel()
    nn.quantize(model, group_size=32, bits=8)
    x = mx.random.normal((2, 64))
    base_out = model(x)
    mx.eval(base_out)

    lora_a = mx.random.normal((4, 64)) * 0.05
    lora_b = mx.random.normal((32, 4)) * 0.05
    lora_sd = LoraStateDictWithStrength(
        state_dict=StateDict({"proj.lora_A.weight": lora_a, "proj.lora_B.weight": lora_b}, size=0, dtype=mx.float32),
        strength=strength,
    )

    handle = attach_loras(model, [lora_sd])
    adapted_out = model(x)
    expected_out = base_out + strength * ((x @ lora_a.T) @ lora_b.T)
    mx.eval(adapted_out, expected_out)
    np.testing.assert_allclose(np.array(adapted_out), np.array(expected_out), atol=1e-4)

    handle.detach()
    restored_out = model(x)
    mx.eval(restored_out)
    np.testing.assert_array_equal(np.array(restored_out), np.array(base_out))


@settings(max_examples=15, deadline=None)
@given(f=st.integers(min_value=4, max_value=10), h=st.integers(min_value=4, max_value=8))
def test_prop_modality_tiler_keeps_first_and_last_frame_keyframes(f: int, h: int) -> None:
    """Bug 3.3: VideoModalityTiler must keep conditioning tokens on first/last frames and seams."""
    tiler = VideoModalityTiler(
        tiling=TileCountConfig(frames=DimensionTilingConfig(num_tiles=2, overlap=1)),
        latent_shape=(f, h, 4),
    )
    from ltx_core_mlx.utils.positions import compute_video_positions

    fps = 24.0
    gen_pos = compute_video_positions(f, h, 4, frame_rate=fps)
    # Place keyframes at first frame (0.5/fps) and last frame ((8*(f-1)+0.5)/fps)
    t_first = 0.5 / fps
    t_last = (8 * (f - 1) + 0.5) / fps
    cond_pos = mx.array([[[t_first, 16.0, 16.0], [t_last, 16.0, 16.0]]], dtype=mx.float32)
    full_pos = mx.concatenate([gen_pos, cond_pos], axis=1)
    n_gen = f * h * 4
    n_total = n_gen + 2

    modality = Modality(
        latent=mx.ones((1, n_total, 4), dtype=mx.float32),
        sigma=mx.array(1.0),
        timesteps=mx.ones((1, n_total), dtype=mx.float32),
        positions=full_pos,
        context=mx.zeros((1, 2, 4), dtype=mx.float32),
    )
    blended = None
    for tile in tiler.tiles:
        tiled_mod, ctx = tiler.tile_modality(modality, tile)
        blended = tiler.blend(tiled_mod.latent, tile, ctx, blended)
    assert blended is not None
    mx.eval(blended)
    # Both conditioning tokens must be kept by >=1 tile so their blended value equals 1.0 (not 0.0!)
    np.testing.assert_allclose(np.array(blended[:, n_gen:, :]), np.ones((1, 2, 4)), atol=1e-5)


# ---------------------------------------------------------------------------
# 6. Regression properties for bugs discovered & fixed via Z3 / Hypothesis
# ---------------------------------------------------------------------------


@settings(max_examples=25, deadline=None)
@given(target_dtype=st.sampled_from([mx.float32, mx.bfloat16, mx.float16]))
def test_prop_fuse_deltas_preserves_untargeted_quantized_uint32(target_dtype: mx.Dtype) -> None:
    """CE-5: Untargeted quantized weights must stay uint32, never cast to float target_dtype."""
    from ltx_core_mlx.loader.fuse_loras import _fuse_deltas

    w_q = mx.zeros((4, 4), dtype=mx.uint32)
    sd = StateDict({"w": w_q, "s": mx.ones((4, 1)), "b": mx.zeros((4, 1))}, size=0, dtype=target_dtype)
    out = _fuse_deltas(None, w_q, "w", target_dtype, True, "s", "b", sd)
    assert out["w"].dtype == mx.uint32


@settings(max_examples=40, deadline=None)
@given(
    length=st.integers(min_value=1, max_value=32),
    left_ramp=st.integers(min_value=0, max_value=48),
    right_ramp=st.integers(min_value=0, max_value=48),
)
def test_prop_rectangular_mask_1d_exact_length(length: int, left_ramp: int, right_ramp: int) -> None:
    """CE-4: compute_rectangular_mask_1d always returns exact shape (length,)."""
    from ltx_core_mlx.model.video_vae.tiling import compute_rectangular_mask_1d

    m = compute_rectangular_mask_1d(length, left_ramp, right_ramp)
    assert m.shape == (length,)


def test_prop_prepare_tiles_for_encoding_rejects_min_overlap_collision() -> None:
    """CE-3: SpatialTilingConfig(64, 0) raises ValueError (not ZeroDivisionError) on clamp collision."""
    from ltx_core_mlx.model.video_vae.tiling import (
        SpatialTilingConfig,
        TemporalTilingConfig,
        TilingConfig,
        prepare_tiles_for_encoding,
    )

    with pytest.raises(ValueError, match="tile_size_in_pixels"):
        prepare_tiles_for_encoding(
            (1, 3, 9, 128, 128),
            TilingConfig(spatial_config=SpatialTilingConfig(tile_size_in_pixels=64, tile_overlap_in_pixels=0)),
        )
    with pytest.raises(ValueError, match="tile_size_in_frames"):
        prepare_tiles_for_encoding(
            (1, 3, 25, 128, 128),
            TilingConfig(temporal_config=TemporalTilingConfig(tile_size_in_frames=16, tile_overlap_in_frames=0)),
        )


def test_prop_split_by_count_rejects_triple_overlap() -> None:
    """CE-2: split_by_count rejects configurations whose tile_size < 2*overlap for num_tiles >= 3."""
    with pytest.raises(ValueError, match="triple-tile overlap"):
        split_by_count(3, overlap=4)(10)


@settings(max_examples=25, deadline=None)
@given(
    pt=st.integers(min_value=1, max_value=4),
    ph=st.integers(min_value=1, max_value=4),
    pw=st.integers(min_value=1, max_value=4),
)
def test_prop_video_patchifier_rejects_unsupported_patch_sizes(pt: int, ph: int, pw: int) -> None:
    """CE-10: VideoLatentPatchifier rejects non-(1,1,1) patch sizes instead of silently ignoring them."""
    from ltx_core_mlx.components.patchifiers import VideoLatentPatchifier

    if (pt, ph, pw) == (1, 1, 1):
        VideoLatentPatchifier(pt, ph, pw)
    else:
        with pytest.raises(NotImplementedError):
            VideoLatentPatchifier(pt, ph, pw)


@settings(max_examples=40, deadline=None)
@given(
    seconds=st.floats(min_value=0.0, max_value=20.0, allow_nan=False, allow_infinity=False),
    min_f=st.integers(min_value=1, max_value=50),
    span=st.integers(min_value=0, max_value=50),
)
def test_prop_seconds_to_clamped_num_frames_always_on_grid(seconds: float, min_f: int, span: int) -> None:
    """CE-1: seconds_to_clamped_num_frames always returns an 8k+1 count in [min_f, max_f] or raises."""
    from ltx_pipelines_mlx.utils.blocks import seconds_to_clamped_num_frames

    max_f = min_f + span
    has_grid_point = any((x - 1) % 8 == 0 for x in range(min_f, max_f + 1))
    if has_grid_point:
        out = seconds_to_clamped_num_frames(seconds, frame_rate=24.0, min_frames=min_f, max_frames=max_f)
        assert min_f <= out <= max_f
        assert (out - 1) % 8 == 0
    else:
        with pytest.raises(ValueError, match="No valid 1 \\+ 8\\*k"):
            seconds_to_clamped_num_frames(seconds, frame_rate=24.0, min_frames=min_f, max_frames=max_f)


@settings(max_examples=25, deadline=None)
@given(
    std=st.sampled_from([0.0, 0.5, 1.0]),
    seq_length=st.integers(min_value=64, max_value=500_000),
)
def test_prop_shifted_logit_normal_never_nan(std: float, seq_length: int) -> None:
    """CE-7: ShiftedLogitNormalTimestepSampler produces finite [0, 1] timesteps even at std=0 or huge seq_length."""
    from ltx_trainer_mlx.timestep_samplers import ShiftedLogitNormalTimestepSampler

    sampler = ShiftedLogitNormalTimestepSampler(std=std)
    t = sampler.sample(batch_size=4, seq_length=seq_length)
    mx.eval(t)
    arr = np.array(t)
    assert np.all(np.isfinite(arr))
    assert np.all((arr >= 0.0) & (arr <= 1.0))


def test_prop_tiled_ltx_model_video_only_no_audio_crash() -> None:
    """CE-9: TiledLTXModel handles video-only (audio_out=None) across multiple tiles."""
    from ltx_core_mlx.components.modality_tiling import TiledLTXModel
    from ltx_core_mlx.utils.positions import compute_video_positions

    tiler = VideoModalityTiler(
        tiling=TileCountConfig(frames=DimensionTilingConfig(num_tiles=2, overlap=1)),
        latent_shape=(4, 2, 2),
    )

    class _VideoOnlyInner:
        def __call__(self, **kwargs):
            return kwargs["video_latent"], None

    wrapped = TiledLTXModel(_VideoOnlyInner(), tiler)
    n = 4 * 2 * 2
    v_out, a_out = wrapped(
        video_latent=mx.ones((1, n, 4), dtype=mx.float32),
        video_positions=compute_video_positions(4, 2, 2, frame_rate=24.0),
        video_timesteps=mx.ones((1, n), dtype=mx.float32),
        timestep=mx.array(1.0),
        video_text_embeds=mx.zeros((1, 2, 4), dtype=mx.float32),
    )
    mx.eval(v_out)
    assert a_out is None
    assert v_out.shape == (1, n, 4)


# ---------------------------------------------------------------------------
# 7. Secondary boundary-guard properties (conditioning, steps, quant, trainer)
# ---------------------------------------------------------------------------


def test_prop_multi_keyframe_isolates_ref_ref_attention() -> None:
    """Appending 2+ keyframes materializes attention_mask isolating ref1 <-> ref2."""
    from ltx_core_mlx.conditioning.types.keyframe_cond import VideoConditionByKeyframeIndex

    F, H, W = 2, 2, 2
    n_noisy = F * H * W
    state = LatentState(
        latent=mx.zeros((1, n_noisy, 4), dtype=mx.float32),
        clean_latent=mx.zeros((1, n_noisy, 4), dtype=mx.float32),
        denoise_mask=mx.ones((1, n_noisy, 1), dtype=mx.float32),
        positions=mx.zeros((1, n_noisy, 3), dtype=mx.float32),
    )
    kf1 = VideoConditionByKeyframeIndex(
        keyframe_latent=mx.ones((1, H * W, 4), dtype=mx.float32),
        frame_idx=0,
        spatial_dims=(1, H, W),
        frame_rate=24.0,
    )
    kf2 = VideoConditionByKeyframeIndex(
        keyframe_latent=mx.ones((1, H * W, 4), dtype=mx.float32),
        frame_idx=1,
        spatial_dims=(1, H, W),
        frame_rate=24.0,
    )
    s1 = kf1.apply(state, (F, H, W))
    assert s1.attention_mask is None  # single keyframe fast path preserved
    s2 = kf2.apply(s1, (F, H, W))
    assert s2.attention_mask is not None
    m = np.array(s2.attention_mask[0])
    # ref1 is [n_noisy : n_noisy + 4], ref2 is [n_noisy + 4 : n_noisy + 8]
    np.testing.assert_array_equal(m[n_noisy : n_noisy + 4, n_noisy + 4 :], 0.0)
    np.testing.assert_array_equal(m[n_noisy + 4 :, n_noisy : n_noisy + 4], 0.0)


@settings(max_examples=25, deadline=None)
@given(f=st.integers(min_value=1, max_value=8), bad_offset=st.integers(min_value=0, max_value=10))
def test_prop_latent_index_cond_rejects_oob_and_preserves_dtype(f: int, bad_offset: int) -> None:
    """VideoConditionByLatentIndex rejects OOB frame_idx and preserves denoise_mask dtype."""
    from ltx_core_mlx.conditioning.types.latent_cond import VideoConditionByLatentIndex

    H, W = 2, 2
    state = LatentState(
        latent=mx.zeros((1, f * H * W, 4), dtype=mx.bfloat16),
        clean_latent=mx.zeros((1, f * H * W, 4), dtype=mx.bfloat16),
        denoise_mask=mx.ones((1, f * H * W, 1), dtype=mx.bfloat16),
        positions=None,
    )
    frame_lat = mx.ones((1, H * W, 4), dtype=mx.bfloat16)
    ok = VideoConditionByLatentIndex(clean_latent=frame_lat, frame_indices=[0], strength=1.0).apply(state, (f, H, W))
    assert ok.denoise_mask.dtype == mx.bfloat16

    with pytest.raises(ValueError, match="out of bounds"):
        VideoConditionByLatentIndex(clean_latent=frame_lat, frame_indices=[f + bad_offset]).apply(state, (f, H, W))
    with pytest.raises(ValueError, match="out of bounds"):
        VideoConditionByLatentIndex(clean_latent=frame_lat, frame_indices=[-1 - bad_offset]).apply(state, (f, H, W))


def test_prop_prompt_relay_rejects_degenerate_segments_and_ranges() -> None:
    """Prompt Relay rejects num_segments==0, negative lengths, and inverted/negative token_ranges."""
    from ltx_core_mlx.conditioning.prompt_relay import distribute_segment_lengths

    with pytest.raises(ValueError):
        distribute_segment_lengths(0, 8)
    with pytest.raises(ValueError):
        distribute_segment_lengths(2, 8, [-1, 4])
    with pytest.raises(ValueError):
        build_relay_mask([(3, 2)], [4], 8, 2, 4, 6)
    with pytest.raises(ValueError):
        build_relay_mask([(-1, 2)], [4], 8, 2, 4, 6)


def test_prop_diffusion_steps_singularity_guards() -> None:
    """Diffusion steps remain finite on sigma==0, sigma==sigma_next, sigma_down==1.0, and reject eta>1."""
    from ltx_core_mlx.components.diffusion_steps import (
        EulerAncestralDiffusionStep,
        EulerCfgPpDiffusionStep,
        Res2sDiffusionStep,
    )

    x = mx.ones((1, 4, 4), dtype=mx.float32)
    x0 = mx.zeros((1, 4, 4), dtype=mx.float32)
    noise = mx.ones((1, 4, 4), dtype=mx.float32)

    alpha_ratio, sigma_down, sigma_up = Res2sDiffusionStep.get_sde_coeff(
        sigma_next=mx.array(0.5), sigma_down=mx.array(1.0)
    )
    assert all(bool(mx.isfinite(v).item()) for v in (alpha_ratio, sigma_down, sigma_up))

    out_r = Res2sDiffusionStep().step(x, x0, mx.array([0.5, 0.5]), 0, noise)
    out_ea = EulerAncestralDiffusionStep(eta=0.5).step(x, x0, mx.array([0.0, 0.5]), 0, noise)
    out_cfgpp = EulerCfgPpDiffusionStep().step(x, x0, mx.array([0.0, 0.5]), 0, x0, noise)
    mx.eval(out_r, out_ea, out_cfgpp)
    assert all(bool(mx.all(mx.isfinite(o)).item()) for o in (out_r, out_ea, out_cfgpp))

    with pytest.raises(ValueError, match="eta"):
        EulerAncestralDiffusionStep(eta=1.5).step(x, x0, mx.array([0.8, 0.4]), 0, noise)


def test_prop_apply_quantization_supports_mixed_bits_and_group_sizes() -> None:
    """apply_quantization derives (bits, group_size) per layer for mixed-precision checkpoints."""
    from ltx_core_mlx.utils.weights import apply_quantization

    class MixedNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(64, 32, bias=False)
            self.l2 = nn.Linear(128, 32, bias=False)

    src = MixedNet()
    nn.quantize(src, group_size=32, bits=4, class_predicate=lambda p, m: p == "l1" and isinstance(m, nn.Linear))
    nn.quantize(src, group_size=64, bits=8, class_predicate=lambda p, m: p == "l2" and isinstance(m, nn.Linear))
    weights = {k: v for k, v in dict(src.parameters()).items()}
    # Flatten nested parameter dict to safetensors-style keys
    flat = {}
    for layer_name, sub in weights.items():
        for k, v in sub.items():
            flat[f"{layer_name}.{k}"] = v

    dst = MixedNet()
    apply_quantization(dst, flat)
    assert dst.l1.bits == 4 and dst.l1.group_size == 32
    assert dst.l2.bits == 8 and dst.l2.group_size == 64


def test_prop_trainer_masked_mse_zero_mask_and_nonuniform_batch() -> None:
    """Trainer masked MSE returns finite 0.0 on all-False mask; non-uniform batch dims raise ValueError."""
    from ltx_trainer_mlx.training_strategies.base_strategy import TrainingStrategy

    pred = mx.ones((2, 4, 8), dtype=mx.float32)
    target = mx.zeros((2, 4, 8), dtype=mx.float32)
    all_false = mx.zeros((2, 4), dtype=mx.bool_)
    loss = TrainingStrategy._masked_mse_loss(pred, target, all_false)
    mx.eval(loss)
    assert bool(mx.isfinite(loss).item()) and float(loss.item()) == 0.0

    with pytest.raises(ValueError, match="Non-uniform batch"):
        TrainingStrategy._extract_uniform_dims(
            {
                "num_frames": mx.array([9, 17]),
                "height": mx.array([4, 4]),
                "width": mx.array([4, 4]),
            }
        )


@settings(max_examples=20, deadline=None)
@given(
    b=st.integers(min_value=1, max_value=2),
    t=st.integers(min_value=8, max_value=48),
    c=st.integers(min_value=1, max_value=6),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_upsample1d_zero_insert_matches_numpy(b: int, t: int, c: int, seed: int) -> None:
    """Bug (issue #34 / ml-explore/mlx#3266): Metal strided-scatter corrupted UpSample1d zero-insert."""
    from ltx_core_mlx.model.audio_vae.vocoder import UpSample1d

    rng = np.random.default_rng(seed)
    x_np = rng.standard_normal((b, t, c)).astype(np.float32)

    up = UpSample1d()
    out = up(mx.array(x_np))
    mx.eval(out)

    x_up = np.zeros((b, t * 2, c), dtype=np.float32)
    x_up[:, ::2, :] = x_np
    xc = np.transpose(x_up, (0, 2, 1)).reshape(b * c, t * 2, 1)
    k = 12
    pad = k // 2
    xc = np.concatenate([np.repeat(xc[:, :1, :], pad, axis=1), xc, np.repeat(xc[:, -1:, :], pad - 1, axis=1)], axis=1)
    win = np.lib.stride_tricks.sliding_window_view(xc[:, :, 0], k, axis=1)
    ref = np.transpose(win.sum(axis=-1).reshape(b, c, -1), (0, 2, 1)) * 2.0
    np.testing.assert_allclose(np.array(out), ref, atol=1e-4, rtol=1e-4)


@settings(max_examples=50, deadline=None)
@given(
    src_frames=st.integers(min_value=1, max_value=500),
    target_frames=st.integers(min_value=1, max_value=500),
)
def test_prop_iclora_reference_frame_alignment_causal_grid(src_frames: int, target_frames: int) -> None:
    """Bug (issue #27): IC-LoRA reference-video load must always snap to 1 + 8k <= min(src, target)."""
    from dataclasses import dataclass

    from ltx_pipelines_mlx import iclora_utils

    @dataclass
    class _Info:
        width: int = 704
        height: int = 480
        num_frames: int = src_frames
        fps: float = 24.0
        duration: float = 1.0
        has_audio: bool = False

    class _Enc:
        def encode(self, video: mx.array) -> mx.array:
            f_lat = max(1, (video.shape[2] - 1) // 8 + 1)
            return mx.zeros((video.shape[0], 128, f_lat, 1, 1))

    captured: list[int] = []

    def _decode(_path: str, starting_frame: int = 0, frame_cap: int | None = None) -> int:
        assert frame_cap is not None
        captured.append(frame_cap)
        return frame_cap

    def _preprocess(frame_cap: int, height: int, width: int) -> mx.array:
        return mx.zeros((1, 3, frame_cap, height, width), dtype=mx.bfloat16)

    with (
        patch.object(iclora_utils, "probe_video_info", return_value=_Info()),
        patch.object(iclora_utils, "decode_video_by_frame", side_effect=_decode),
        patch.object(iclora_utils, "video_preprocess", side_effect=_preprocess),
    ):
        iclora_utils.append_ic_lora_reference_video_conditionings(
            conditionings=[],
            video_conditioning=[("/fake.mp4", 1.0)],
            height=480,
            width=704,
            num_frames=target_frames,
            video_encoder=_Enc(),
            reference_downscale_factor=2,
            frame_rate=24.0,
        )

    assert len(captured) == 1
    loaded = captured[0]
    cap = min(src_frames, target_frames)
    assert (loaded - 1) % 8 == 0
    if cap >= 9:
        assert 9 <= loaded <= cap
        assert cap - loaded < 8
    else:
        assert loaded == 9


@settings(max_examples=12, deadline=None)
@given(
    pinned=st.integers(min_value=1, max_value=6),
    seed=st.integers(min_value=0, max_value=1000),
)
def test_prop_res2s_preserves_pinned_conditioning_tokens(pinned: int, seed: int) -> None:
    """Bug (test_res2s_anchor_mask): res2s_denoise_loop must never re-noise denoise_mask==0 tokens."""
    from ltx_core_mlx.components.guiders import create_multimodal_guider_factory
    from ltx_core_mlx.model.transformer.model import LTXModel, X0Model
    from ltx_pipelines_mlx.utils.samplers import res2s_denoise_loop

    mx.random.seed(seed)
    model = X0Model(
        LTXModel(
            LTXModelConfig(
                num_layers=1,
                video_dim=16,
                audio_dim=16,
                video_num_heads=2,
                audio_num_heads=2,
                video_head_dim=8,
                audio_head_dim=8,
                av_cross_num_heads=2,
                av_cross_head_dim=8,
            )
        )
    )
    n_v, n_a = 8, 6
    v_clean = mx.random.normal((1, n_v, 128)).astype(mx.bfloat16)
    v_gen = mx.random.normal((1, n_v, 128)).astype(mx.bfloat16)
    v_mask = mx.ones((1, n_v, 1), dtype=mx.bfloat16)
    v_mask[:, :pinned] = 0.0
    v_state = LatentState(latent=mx.where(v_mask == 0, v_clean, v_gen), clean_latent=v_clean, denoise_mask=v_mask)

    a_clean = mx.random.normal((1, n_a, 128)).astype(mx.bfloat16)
    a_mask = mx.ones((1, n_a, 1), dtype=mx.bfloat16)
    a_mask[:, : min(pinned, n_a)] = 0.0
    a_state = LatentState(
        latent=mx.where(a_mask == 0, a_clean, mx.random.normal((1, n_a, 128)).astype(mx.bfloat16)),
        clean_latent=a_clean,
        denoise_mask=a_mask,
    )

    params = MultiModalGuiderParams(cfg_scale=2.0, stg_scale=0.0, rescale_scale=0.0, modality_scale=1.0, stg_blocks=[])
    neg = mx.zeros((1, 2, 16), dtype=mx.bfloat16)
    out = res2s_denoise_loop(
        model=model,
        video_state=v_state,
        audio_state=a_state,
        video_text_embeds=mx.zeros((1, 2, 16), dtype=mx.bfloat16),
        audio_text_embeds=mx.zeros((1, 2, 16), dtype=mx.bfloat16),
        video_guider_factory=create_multimodal_guider_factory(params, negative_context=neg),
        audio_guider_factory=create_multimodal_guider_factory(params, negative_context=neg),
        sigmas=[1.0, 0.5, 0.1],
        show_progress=False,
        bongmath=False,
    )
    mx.eval(out.video_latent, out.audio_latent)
    assert mx.array_equal(out.video_latent[:, :pinned], v_clean[:, :pinned]).item()
    ap = min(pinned, n_a)
    assert mx.array_equal(out.audio_latent[:, :ap], a_clean[:, :ap]).item()


@settings(max_examples=40, deadline=None)
@given(
    sigma_s=st.floats(min_value=0.05, max_value=0.99, allow_nan=False, allow_infinity=False),
    frac=st.floats(min_value=0.05, max_value=0.95, allow_nan=False, allow_infinity=False),
    eta=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    s_noise=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
)
def test_prop_euler_cfg_pp_step_matches_reference_and_finite(
    sigma_s: float, frac: float, eta: float, s_noise: float
) -> None:
    """Bug (test_euler_cfg_pp): EulerCfgPpDiffusionStep must match upstream formula and stay finite."""
    import math

    from ltx_core_mlx.components.diffusion_steps import EulerCfgPpDiffusionStep

    sigma_t = sigma_s * frac
    x = [0.4, -0.8, 1.2, -0.1]
    x0 = [0.2, -0.3, 0.5, 0.0]
    u = [0.1, -0.2, 0.3, 0.4]
    n = [0.5, -0.5, 1.0, -1.0]

    got = EulerCfgPpDiffusionStep(eta=eta, s_noise=s_noise).step(
        sample=mx.array(x, dtype=mx.float32),
        denoised_sample=mx.array(x0, dtype=mx.float32),
        sigmas=mx.array([sigma_s, sigma_t, 0.0], dtype=mx.float32),
        step_index=0,
        uncond_denoised=mx.array(u, dtype=mx.float32),
        noise=mx.array(n, dtype=mx.float32),
    )
    mx.eval(got)
    assert bool(mx.all(mx.isfinite(got)).item())

    eps = 2.0**-23
    a_s, a_t = max(1.0 - sigma_s, eps), max(1.0 - sigma_t, eps)
    rs, rt = sigma_s / a_s, sigma_t / a_t
    if eta > 0.0:
        var = rt**2 * max(rs**2 - rt**2, 0.0) / rs**2
        up = min(eta * math.sqrt(var), rt)
        down = a_t * math.sqrt(max(rt**2 - up**2, 0.0))
    else:
        up, down = 0.0, a_t * rt
    want = [
        a_t * x0i + down * ((xi - a_s * ui) / sigma_s) + (a_t * ni * s_noise * up if eta > 0 and s_noise > 0 else 0.0)
        for xi, x0i, ui, ni in zip(x, x0, u, n)
    ]
    np.testing.assert_allclose(np.array(got), np.array(want, dtype=np.float32), atol=1e-4, rtol=1e-4)


@settings(max_examples=50, deadline=None)
@given(k=st.integers(min_value=1, max_value=200))
def test_prop_dfr_resolve_canvas_grid_and_latent_borders(k: int) -> None:
    """DFR resolve_canvas always stays on 8k+1 grid and every slot boundary maps to a valid latent index."""
    from ltx_pipelines_mlx.dfr_layout import pixel_to_latent_index, resolve_canvas

    num_frames = 8 * k + 1
    canvas, seg, positions = resolve_canvas(num_frames)
    assert canvas >= num_frames
    assert (canvas - 1) % 8 == 0
    assert (canvas - 1) % seg == 0
    assert canvas - num_frames < seg
    assert positions[-1] == canvas - 1
    for p in positions:
        assert pixel_to_latent_index(p) * 8 == p
