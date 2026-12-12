"""Formal Z3 SMT verification of implicit invariants in ltx-2-mlx.

Each `test_prove_*` encodes an implicit codebase invariant over unbounded
integers or reals and asks Z3 to find a counterexample (negation of the
property). `z3.unsat` is a formal proof that no counterexample exists anywhere
in the domain.

Each `test_counterexample_*` encodes a suspected invariant violation discovered
during codebase audit and asserts that Z3 returns `z3.sat` with a concrete
witness model that violates the invariant.
"""

from __future__ import annotations

import z3


def _assert_proved(solver: z3.Solver, label: str) -> None:
    result = solver.check()
    assert result == z3.unsat, f"Invariant {label} FAILED with counterexample: {solver.model()}"


def _assert_counterexample(solver: z3.Solver, label: str) -> z3.ModelRef:
    result = solver.check()
    assert result == z3.sat, f"Expected counterexample for {label}, but Z3 returned {result}"
    return solver.model()


# ---------------------------------------------------------------------------
# 1. Frame & resolution snapping invariants (INV-1.1, INV-1.2, INV-1.3)
# ---------------------------------------------------------------------------


def test_prove_snap_frames_to_grid_invariants() -> None:
    """INV-1.1: snap_frames_to_grid(n, t) = ((n - 1) // t) * t + 1.

    For all n >= 1, t >= 1:
      1. (s - 1) % t == 0
      2. 1 <= s <= n
      3. n - s < t
      4. Idempotency: snap(snap(n, t), t) == snap(n, t)
      5. Monotonicity: n1 <= n2 => snap(n1, t) <= snap(n2, t)
    """
    n, n2, t = z3.Ints("n n2 t")
    s = ((n - 1) / t) * t + 1
    s2 = ((n2 - 1) / t) * t + 1
    s_idem = ((s - 1) / t) * t + 1

    solver = z3.Solver()
    solver.add(n >= 1, n2 >= 1, t >= 1, n <= n2)
    prop = z3.And(
        (s - 1) % t == 0,
        s >= 1,
        s <= n,
        n - s < t,
        s_idem == s,
        s <= s2,
    )
    solver.add(z3.Not(prop))
    _assert_proved(solver, "INV-1.1 snap_frames_to_grid")


def test_prove_video_latent_decode_roundtrip_iff_causal_grid() -> None:
    """INV-1.2: 8 * ((n + 7) // 8) - 7 == n iff (n - 1) % 8 == 0 (for n >= 1)."""
    n = z3.Int("n")
    f_lat = (n + 7) / 8
    decoded = 8 * f_lat - 7

    solver = z3.Solver()
    solver.add(n >= 1)
    solver.add(z3.Not((decoded == n) == ((n - 1) % 8 == 0)))
    _assert_proved(solver, "INV-1.2 latent decode roundtrip iff 8k+1")


def test_prove_snap_output_dimensions_invariants() -> None:
    """INV-1.3: snap_output_dimensions(dim, g) = max(g, (dim // g) * g).

    For all dim >= 1 and g in {32, 64}:
      1. out % g == 0 and out >= g
      2. When g == 64 (two-stage), half-res (out // 2) % 32 == 0
      3. Idempotency: snap(snap(dim, g), g) == snap(dim, g)
      4. Never rounds up when dim >= g: dim >= g => out <= dim
    """
    dim, g = z3.Ints("dim g")

    def snap(x: z3.ArithRef, mod: z3.ArithRef) -> z3.ArithRef:
        floored = (x / mod) * mod
        return z3.If(floored >= mod, floored, mod)

    out = snap(dim, g)
    out_idem = snap(out, g)

    solver = z3.Solver()
    solver.add(dim >= 1, z3.Or(g == 32, g == 64))
    prop = z3.And(
        out % g == 0,
        out >= g,
        z3.Implies(g == 64, (out / 2) % 32 == 0),
        out_idem == out,
        z3.Implies(dim >= g, out <= dim),
    )
    solver.add(z3.Not(prop))
    _assert_proved(solver, "INV-1.3 snap_output_dimensions")


# ---------------------------------------------------------------------------
# 2. Patchify / unpatchify index bijections (INV-2.1, INV-2.3)
# ---------------------------------------------------------------------------


def test_prove_video_patchify_index_bijection() -> None:
    """INV-2.1: Mixed-radix row-major bijection (a, b) -> idx = a * B + b
    is injective and surjective onto [0, A*B) for all unbounded A, B >= 1.
    By structural composition, (f, h, w) <-> (f*H + h)*W + w is a bijection onto [0, F*H*W).
    """
    A, B, a1, b1, a2, b2, idx = z3.Ints("A B a1 b1 a2 b2 idx")

    # Injectivity: a1 * B + b1 == a2 * B + b2 with 0 <= b1, b2 < B => a1 == a2 and b1 == b2
    s_inj = z3.Solver()
    s_inj.add(A >= 1, B >= 1, a1 >= 0, a1 < A, b1 >= 0, b1 < B, a2 >= 0, a2 < A, b2 >= 0, b2 < B)
    s_inj.add(a1 * B + b1 == a2 * B + b2)
    s_inj.add(z3.Not(z3.And(a1 == a2, b1 == b2)))
    _assert_proved(s_inj, "INV-2.1 mixed-radix injectivity")

    # Surjectivity: for any 0 <= idx < A * B, (idx // B, idx % B) lies in [0, A) x [0, B)
    # and reconstructs idx exactly.
    s_surj = z3.Solver()
    s_surj.add(A >= 1, B >= 1, idx >= 0, idx < A * B)
    q, r = idx / B, idx % B
    s_surj.add(z3.Not(z3.And(q >= 0, q < A, r >= 0, r < B, q * B + r == idx)))
    _assert_proved(s_surj, "INV-2.1 mixed-radix surjectivity")


# ---------------------------------------------------------------------------
# 3. Causal RoPE position intervals & FPS recovery (INV-3.1)
# ---------------------------------------------------------------------------


def test_prove_causal_video_positions_cover_and_fps_recovery() -> None:
    """INV-3.1: Causal video frame intervals [max(0, 8i-7), max(0, 8i+1)) partition [0, 8F-7)
    with no gaps/overlaps, are strictly increasing, and t_0 = 0.5 / fps recovers fps exactly.
    """
    i = z3.Int("i")
    fps = z3.Real("fps")

    def start(k: z3.ArithRef) -> z3.ArithRef:
        return z3.If(8 * k - 7 > 0, 8 * k - 7, 0)

    def end(k: z3.ArithRef) -> z3.ArithRef:
        return 8 * k + 1

    # Adjacent intervals touch seamlessly and have positive length
    s = z3.Solver()
    s.add(i >= 0, fps > 0)
    t0 = (z3.ToReal(start(z3.IntVal(0))) + z3.ToReal(end(z3.IntVal(0)))) / (2 * fps)
    prop = z3.And(
        start(z3.IntVal(0)) == 0,
        start(i) < end(i),
        end(i) == start(i + 1),
        1 / (2 * t0) == fps,
    )
    s.add(z3.Not(prop))
    _assert_proved(s, "INV-3.1 causal video positions & fps recovery")


# ---------------------------------------------------------------------------
# 4. Rectified-flow equations & denoise_mask preservation (INV-4.2, INV-4.3)
# ---------------------------------------------------------------------------


def test_prove_rectified_flow_inverse_and_mask_preservation() -> None:
    """INV-4.2 / INV-4.3:
    1. to_velocity and to_denoised are exact inverses for sigma != 0.
    2. For a preserved token (mask == 0), blending clean and denoised preserves clean
       identically, and Euler step with x0 = clean, x = clean stays at clean.
    """
    x, x0, clean, sigma, sigma_next = z3.Reals("x x0 clean sigma sigma_next")

    v = (x - x0) / sigma
    x0_rec = x - sigma * v
    x_from_v = x0 + sigma * v

    # Preserved token (mask=0) starting at clean: x0_blended = clean, v = (clean - clean)/sigma = 0
    v_preserved = (clean - clean) / sigma
    x_next_preserved = clean + (sigma_next - sigma) * v_preserved

    s = z3.Solver()
    s.add(sigma > 0, sigma <= 1, sigma_next >= 0, sigma_next < sigma)
    prop = z3.And(
        x0_rec == x0,
        x_from_v == x,
        x_next_preserved == clean,
    )
    s.add(z3.Not(prop))
    _assert_proved(s, "INV-4.2/4.3 rectified-flow inverse & preserved token stability")


# ---------------------------------------------------------------------------
# 5. Attention mask symmetry & prompt relay anchor (INV-5.1, INV-5.2)
# ---------------------------------------------------------------------------


def test_prove_attention_mask_block_symmetry_and_diagonal() -> None:
    """INV-5.1: build_attention_mask block update preserves symmetry and diagonal == 1."""
    # Symbolic 3-block system: noisy (N), existing ref (R1), new ref (R2)
    # Cross weight c1 between N<->R1, c2 between N<->R2; R1<->R2 is 0; diagonals are 1.
    c1, c2 = z3.Reals("c1 c2")
    blocks = [
        [z3.RealVal(1), c1, c2],
        [c1, z3.RealVal(1), z3.RealVal(0)],
        [c2, z3.RealVal(0), z3.RealVal(1)],
    ]
    s = z3.Solver()
    s.add(c1 >= 0, c1 <= 1, c2 >= 0, c2 <= 1)
    checks = []
    for r in range(3):
        checks.append(blocks[r][r] == 1)
        for c in range(3):
            checks.append(blocks[r][c] == blocks[c][r])
    s.add(z3.Not(z3.And(*checks)))
    _assert_proved(s, "INV-5.1 block attention mask symmetry and unit diagonal")


def test_prove_prompt_relay_floored_midpoint_has_zero_penalty_anchor() -> None:
    """INV-5.2: For every segment [start, start + length) with length >= 1,
    the floored midpoint m = start + (length - 1) // 2 is an integer frame inside
    [start, start + length) whose distance to m is 0 (exact 0.0 bias anchor).
    """
    start, length = z3.Ints("start length")
    mid = start + (length - 1) / 2

    s = z3.Solver()
    s.add(start >= 0, length >= 1)
    prop = z3.And(start <= mid, mid < start + length, mid - mid == 0)
    s.add(z3.Not(prop))
    _assert_proved(s, "INV-5.2 prompt relay floored midpoint anchor")


# ---------------------------------------------------------------------------
# 6. Tiling trapezoidal overlap-add partition of unity (INV-6.1)
# ---------------------------------------------------------------------------


def test_prove_trapezoidal_partition_of_unity_two_tile_overlap() -> None:
    """INV-6.1: For two adjacent tiles overlapping by R >= 1 with left_starts_from_0=False,
    fade_in[k] = (k + 1) / (R + 1) and fade_out[k] = (R - k) / (R + 1) sum to 1 for all 0 <= k < R.
    For causal left_starts_from_0=True (left_ramp = R + 1, right_ramp = R),
    fade_in[0] == 0 and fade_in[k] + fade_out[k - 1] == 1 for all 1 <= k <= R.
    """
    R, k = z3.Ints("R k")

    # Non-causal (spatial / modality tiling)
    s1 = z3.Solver()
    s1.add(R >= 1, k >= 0, k < R)
    fade_in = z3.ToReal(k + 1) / z3.ToReal(R + 1)
    fade_out = z3.ToReal(R - k) / z3.ToReal(R + 1)
    s1.add(z3.Not(fade_in + fade_out == 1))
    _assert_proved(s1, "INV-6.1 non-causal trapezoidal partition of unity")

    # Causal temporal (left_starts_from_0=True: fade_in has R+1 points 0, 1/(R+1), ..., R/(R+1))
    s2 = z3.Solver()
    s2.add(R >= 1, k >= 1, k <= R)
    fade_in_c = z3.ToReal(k) / z3.ToReal(R + 1)
    fade_out_c = z3.ToReal(R + 1 - k) / z3.ToReal(R + 1)
    s2.add(z3.Not(fade_in_c + fade_out_c == 1))
    _assert_proved(s2, "INV-6.1 causal trapezoidal partition of unity")


# ---------------------------------------------------------------------------
# 7. Quantization parameter unique recovery (INV-7.1)
# ---------------------------------------------------------------------------


def test_prove_quantization_params_unique_recovery() -> None:
    """INV-7.1: Given in_features > 0, bits in {2,3,4,6,8}, group_size in {32,64,128}
    with in_features % group_size == 0 and (in_features * bits) % 32 == 0,
    (packed_cols, scales_cols) uniquely determines (bits, group_size).
    """
    in_f = z3.Int("in_f")
    b1, b2, g1, g2 = z3.Ints("b1 b2 g1 g2")

    def valid_bits(b: z3.ArithRef) -> z3.BoolRef:
        return z3.Or(b == 2, b == 3, b == 4, b == 6, b == 8)

    def valid_group(g: z3.ArithRef) -> z3.BoolRef:
        return z3.Or(g == 32, g == 64, g == 128)

    s = z3.Solver()
    s.add(in_f > 0, valid_bits(b1), valid_bits(b2), valid_group(g1), valid_group(g2))
    s.add(in_f % g1 == 0, in_f % g2 == 0)
    s.add((in_f * b1) % 32 == 0, (in_f * b2) % 32 == 0)
    # Same packed_cols and scales_cols
    s.add((in_f * b1) / 32 == (in_f * b2) / 32)
    s.add(in_f / g1 == in_f / g2)
    s.add(z3.Not(z3.And(b1 == b2, g1 == g2)))
    _assert_proved(s, "INV-7.1 quantization parameter uniqueness")


# ---------------------------------------------------------------------------
# 8. Retake audio window contiguity (INV-2.6)
# ---------------------------------------------------------------------------


def test_prove_retake_audio_window_contiguity() -> None:
    """INV-2.6: Audio token overlap predicate max(0, 4i+1) > T0 and max(0, 4i-3) < T1
    is convex in i: if i1 < i2 < i3 and both i1 and i3 overlap [T0, T1), then i2 also overlaps.
    """
    i1, i2, i3 = z3.Ints("i1 i2 i3")
    T0, T1 = z3.Reals("T0 T1")

    def overlaps(idx: z3.ArithRef) -> z3.BoolRef:
        lo = z3.If(4 * idx - 3 > 0, z3.ToReal(4 * idx - 3), z3.RealVal(0))
        hi = z3.If(4 * idx + 1 > 0, z3.ToReal(4 * idx + 1), z3.RealVal(0))
        return z3.And(hi > T0, lo < T1)

    s = z3.Solver()
    s.add(i1 >= 0, i1 < i2, i2 < i3, T0 < T1)
    s.add(overlaps(i1), overlaps(i3), z3.Not(overlaps(i2)))
    _assert_proved(s, "INV-2.6 retake audio window contiguity")


# ===========================================================================
# COUNTEREXAMPLE WITNESSES (Z3 proves these implicit invariants are VIOLATED)
# ===========================================================================


def test_counterexample_seconds_to_clamped_violates_causal_grid() -> None:
    """CE-1 (INV-1.1): seconds_to_clamped_num_frames can return a non-8k+1 frame count
    when clamping ceil_grid(min_frames) against max_frames and no grid point lies in [min, max].
    """
    min_f, max_f, t = z3.Ints("min_f max_f t")
    # ceil((min_f - 1) / t) * t + 1
    ceil_grid = ((min_f - 1 + t - 1) / t) * t + 1
    clamped = z3.If(ceil_grid <= max_f, ceil_grid, max_f)

    s = z3.Solver()
    s.add(t == 8, min_f >= 1, min_f <= max_f, max_f <= 100)
    s.add((clamped - 1) % t != 0)
    model = _assert_counterexample(s, "CE-1 seconds_to_clamped_num_frames grid violation")
    assert (model.eval(clamped).as_long() - 1) % 8 != 0


def test_counterexample_split_by_count_triple_overlap_breaks_unity() -> None:
    """CE-2 (INV-6.1): split_by_count only enforces tile_size > overlap (not tile_size >= 2*overlap).
    Z3 finds (dim_size, num_tiles, overlap) where tile_size > overlap yet 2*overlap > tile_size,
    causing 3 tiles to overlap and breaking unnormalized partition of unity.
    """
    dim_size, num_tiles, overlap = z3.Ints("dim_size num_tiles overlap")
    # Effective tile_size for split_by_count: ceil((dim_size + (num_tiles - 1)*overlap) / num_tiles)
    tile_size = (dim_size + (num_tiles - 1) * overlap + num_tiles - 1) / num_tiles

    s = z3.Solver()
    s.add(num_tiles >= 3, overlap >= 1, dim_size >= num_tiles)
    s.add(tile_size > overlap)  # passes split_by_count's guard
    s.add(2 * overlap > tile_size)  # yet left_ramp + right_ramp > tile_size (triple overlap!)
    model = _assert_counterexample(s, "CE-2 split_by_count triple-overlap")
    assert 2 * model.eval(overlap).as_long() > model.eval(tile_size).as_long()


def test_counterexample_prepare_tiles_min_overlap_div_zero() -> None:
    """CE-3 (INV-6.2): SpatialTilingConfig allows tile_size_px=64, overlap_px=0,
    then prepare_tiles_for_encoding clamps overlap_px = max(overlap_px, 64),
    making tile_size_px - overlap_px == 0 (ZeroDivisionError).
    """
    tile_px, overlap_px = z3.Ints("tile_px overlap_px")
    clamped_overlap = z3.If(overlap_px >= 64, overlap_px, 64)

    s = z3.Solver()
    s.add(tile_px >= 64, tile_px % 32 == 0)
    s.add(overlap_px >= 0, overlap_px % 32 == 0, overlap_px < tile_px)  # valid SpatialTilingConfig
    s.add(tile_px - clamped_overlap <= 0)  # division by zero or negative stride after clamp!
    model = _assert_counterexample(s, "CE-3 prepare_tiles_for_encoding min-overlap clamp")
    assert model.eval(tile_px).as_long() == 64


def test_counterexample_rectangular_mask_length_overflow() -> None:
    """CE-4 (INV-6.1): compute_rectangular_mask_1d concatenates zeros(left_ramp) with mask[left_ramp:],
    which returns length = left_ramp > requested length whenever left_ramp > length.
    """
    length, left_ramp = z3.Ints("length left_ramp")
    out_len = left_ramp + z3.If(length - left_ramp > 0, length - left_ramp, 0)

    s = z3.Solver()
    s.add(length >= 1, left_ramp >= 0)
    s.add(out_len != length)
    model = _assert_counterexample(s, "CE-4 compute_rectangular_mask_1d length overflow")
    assert model.eval(out_len).as_long() > model.eval(length).as_long()


# ---------------------------------------------------------------------------
# 9. DFR canvas layout, DiffVAE tiling, and CFG++ algebraic proofs
# ---------------------------------------------------------------------------


def test_prove_dfr_resolve_canvas_grid_and_slots() -> None:
    """INV-1.4: DFR resolve_canvas(num_frames) with segment in {24, 32} always produces:
      1. (canvas - 1) % 8 == 0  (stays on causal VAE grid)
      2. canvas >= num_frames and canvas - num_frames < segment
      3. (canvas - 1) % segment == 0
      4. Every slot boundary k * segment is divisible by 8 (valid latent border).
    """
    k, slot_idx = z3.Ints("k slot_idx")
    num_frames = 8 * k + 1
    content = num_frames - 1

    pad24 = (-content) % 24
    pad32 = (-content) % 32
    # choose_segment_length picks min padding; larger segment (32) wins ties
    segment = z3.If(pad32 <= pad24, z3.IntVal(32), z3.IntVal(24))
    pad = z3.If(pad32 <= pad24, pad32, pad24)
    canvas = content + pad + 1

    s = z3.Solver()
    s.add(k >= 1, slot_idx >= 1, slot_idx * segment <= canvas - 1)
    prop = z3.And(
        (canvas - 1) % 8 == 0,
        canvas >= num_frames,
        canvas - num_frames < segment,
        (canvas - 1) % segment == 0,
        (slot_idx * segment) % 8 == 0,
    )
    s.add(z3.Not(prop))
    _assert_proved(s, "INV-1.4 DFR resolve_canvas grid and slot borders")


def test_prove_diffvae_split_by_size_coverage() -> None:
    """INV-6.3: In diffusion_decoder/tiling.py split_by_size(length, size, overlap):
    For all length > size > overlap >= 0, n = (length + size - 2*overlap - 1) // (size - overlap)
    satisfies n >= 2 and last_start = (n - 1) * (size - overlap) satisfies
    last_start < length <= last_start + size (exact coverage with positive last tile <= size).
    """
    length, size, overlap = z3.Ints("length size overlap")
    step = size - overlap
    n = (length + size - 2 * overlap - 1) / step
    last_start = (n - 1) * step

    s = z3.Solver()
    s.add(overlap >= 0, size > overlap, length > size)
    prop = z3.And(n >= 2, last_start < length, length <= last_start + size)
    s.add(z3.Not(prop))
    _assert_proved(s, "INV-6.3 diffvae split_by_size coverage")


def test_prove_diffvae_propagate_temporal_stride2_overlap_preservation() -> None:
    """INV-2.7: propagate_temporal(iv, stride=2) maps [0, e1) -> [0, 2*e1 - 1)
    and [s2, e2) (s2 > 0) -> [2*s2 - 1, 2*e2 - 1), preserving overlap exactly as 2*(e1 - s2).
    """
    e1, s2, e2 = z3.Ints("e1 s2 e2")
    p_e1 = 2 * e1 - 1
    p_s2 = 2 * s2 - 1
    p_e2 = 2 * e2 - 1

    s = z3.Solver()
    s.add(s2 > 0, e1 > s2, e2 > e1)
    prop = z3.And(p_e1 - p_s2 == 2 * (e1 - s2), p_s2 > 0, p_e2 > p_e1)
    s.add(z3.Not(prop))
    _assert_proved(s, "INV-2.7 diffvae propagate_temporal stride-2 overlap")


def test_prove_cfgpp_ancestral_variance_nonnegative() -> None:
    """INV-4.4: In EulerCfgPpDiffusionStep, for all 0 < sigma_t < sigma_s < 1 and 0 <= eta <= 1:
    rs = sigma_s / (1 - sigma_s) > rt = sigma_t / (1 - sigma_t) > 0,
    so variance = rt^2 * (rs^2 - rt^2) / rs^2 > 0 and eta^2 * variance <= rt^2 (sqrt domain valid).
    """
    sigma_s, sigma_t, eta = z3.Reals("sigma_s sigma_t eta")
    rs = sigma_s / (1 - sigma_s)
    rt = sigma_t / (1 - sigma_t)
    variance = (rt * rt) * (rs * rs - rt * rt) / (rs * rs)

    s = z3.Solver()
    s.add(sigma_t > 0, sigma_t < sigma_s, sigma_s < 1, eta >= 0, eta <= 1)
    prop = z3.And(rs > rt, rt > 0, variance > 0, (eta * eta) * variance <= rt * rt)
    s.add(z3.Not(prop))
    _assert_proved(s, "INV-4.4 CFG++ ancestral variance bounds")


def test_counterexample_diffvae_grow_last_tile_triple_overlap() -> None:
    """CE-5 (INV-6.3): In diffusion_decoder/tiling.py, _grow_last_tile_to_min extends
    the last tile backwards to min_tile_size, setting prev.right_ramp = prev.end - (length - min_tile_size).
    _validate_intervals only checks left_ramp <= length and right_ramp <= length separately,
    NOT left_ramp + right_ramp <= length. Z3 finds a concrete (length, size, overlap, min_tile_size)
    with >= 3 tiles that passes _validate_intervals yet has prev.left_ramp + prev.right_ramp > size
    (triple-tile overlap, breaking partition of unity).
    """
    length, size, overlap, min_tile = z3.Ints("length size overlap min_tile")
    step = size - overlap
    # 3 tiles: [0, size), [step, step + size), [2*step, length)
    prev_end = step + size
    last_start = 2 * step
    last_len = length - last_start
    new_start = length - min_tile
    new_overlap = prev_end - new_start

    s = z3.Solver()
    s.add(overlap >= 1, size > overlap, min_tile >= 1, min_tile <= size)
    # Exactly 3 tiles from split_by_size
    s.add(last_start < length, length <= last_start + size)
    # Trigger _grow_last_tile_to_min
    s.add(last_len < min_tile)
    # Passes _validate_intervals (prev.left_ramp == overlap <= size, new_overlap <= size)
    s.add(new_overlap >= 0, new_overlap <= size)
    # Yet prev.left_ramp + prev.right_ramp > size => tile 0 and tile 2 overlap inside tile 1!
    s.add(overlap + new_overlap > size)
    model = _assert_counterexample(s, "CE-5 diffvae _grow_last_tile_to_min triple overlap")
    assert model.eval(overlap + new_overlap).as_long() > model.eval(size).as_long()
