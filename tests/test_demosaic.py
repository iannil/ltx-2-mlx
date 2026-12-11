"""Unit and integration tests for video demosaic utilities, pipeline, CLI, and V2V preprocess."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from ltx_core_mlx.utils.ffmpeg import find_ffmpeg, probe_video_info
from ltx_pipelines_mlx.cli import _build_parser
from ltx_pipelines_mlx.demosaic import DemosaicPipeline
from ltx_pipelines_mlx.demosaic_utils import (
    BBox,
    apply_mosaic_to_frame,
    apply_mosaic_to_frames,
    bbox_from_mask,
    composite_roi_into_frame,
    compute_roi_model_dims,
    compute_temporal_windows,
    compute_window_roi,
    decode_video_frames_rgb,
    detect_mosaic_mask_grid,
    encode_frames_with_audio,
    mask_from_bbox,
    parse_bbox,
    temporal_blend_weights,
    track_and_smooth_boxes,
)
from ltx_trainer_mlx.preprocess import _resolve_reference_videos


def _make_textured_frame(height: int = 256, width: int = 320, seed: int = 0) -> np.ndarray:
    """Create a rich textured RGB frame (smooth gradients + fine high-frequency detail)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    r = 128.0 + 70.0 * np.sin(xx / 17.0 + yy / 29.0) + rng.normal(0, 14.0, (height, width))
    g = 128.0 + 70.0 * np.cos(xx / 23.0 - yy / 19.0) + rng.normal(0, 14.0, (height, width))
    b = 128.0 + 70.0 * np.sin((xx + yy) / 15.0) + rng.normal(0, 14.0, (height, width))
    return np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)


def _make_video_with_audio(path: Path, frames: list[np.ndarray], fps: float = 24.0) -> Path:
    """Write an MP4 with both RGB frames and a real 48 kHz sine audio track."""
    raw_video = path.with_suffix(".noaudio.mp4")
    encode_frames_with_audio(frames, str(raw_video), fps=fps, audio_source_path=None, crf=12)

    duration = len(frames) / fps
    ffmpeg = find_ffmpeg()
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        str(raw_video),
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=48000:duration={duration:.3f}",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        str(path),
    ]
    subprocess.run(cmd, check=True)
    raw_video.unlink(missing_ok=True)
    return path


def test_parse_bbox_pixels_and_normalized():
    px = parse_bbox("10,20,110,220", frame_width=320, frame_height=240)
    assert px == BBox(10, 20, 110, 220)

    norm = parse_bbox("0.25,0.5,0.75,1.0", frame_width=400, frame_height=200)
    assert norm == BBox(100, 100, 300, 200)

    with pytest.raises(ValueError):
        parse_bbox("10,20,30", frame_width=100, frame_height=100)


def test_grid_mosaic_detector_finds_synthetic_mosaic_and_ignores_clean():
    clean = _make_textured_frame(256, 320, seed=7)
    clean_mask = detect_mosaic_mask_grid(clean)
    # Clean textured frame should have near-zero false positives
    assert clean_mask.mean() < 0.02

    gt_box = BBox(96, 64, 224, 192)
    mosaiced = apply_mosaic_to_frame(clean, gt_box, block_size=16)
    pred_mask = detect_mosaic_mask_grid(mosaiced)

    gt_mask = mask_from_bbox(gt_box, 256, 320)
    intersection = np.logical_and(pred_mask >= 0.5, gt_mask >= 0.5).sum()
    recall = intersection / gt_mask.sum()
    precision = intersection / max(1, (pred_mask >= 0.5).sum())

    assert recall > 0.70, f"Expected high recall on synthetic mosaic, got {recall:.3f}"
    assert precision > 0.65, f"Expected high precision on synthetic mosaic, got {precision:.3f}"


def test_track_and_smooth_boxes_interpolates_short_gaps():
    boxes = [
        BBox(100, 100, 200, 200),
        None,
        None,
        BBox(130, 100, 230, 200),
    ]
    smoothed = track_and_smooth_boxes(boxes, frame_width=640, frame_height=480, max_gap=4, smooth_radius=0)
    assert all(b is not None for b in smoothed)
    assert smoothed[1] == BBox(110, 100, 210, 200)
    assert smoothed[2] == BBox(120, 100, 220, 200)


def test_window_roi_and_model_dims_are_aligned_to_32():
    boxes = [BBox(100, 80, 180, 140), BBox(110, 85, 190, 150)]
    roi = compute_window_roi(boxes, frame_width=640, frame_height=480, context_scale=2.0)
    assert roi is not None
    assert roi.x1 <= 100 and roi.x2 >= 190
    assert roi.y1 <= 80 and roi.y2 >= 150

    mh, mw = compute_roi_model_dims(roi, target_long_side=512, multiple=32)
    assert mh % 32 == 0 and mw % 32 == 0
    assert max(mh, mw) == 512


def test_temporal_windows_cover_full_video_with_overlap():
    windows = compute_temporal_windows(total_frames=80, window_frames=33, overlap_frames=8)
    assert windows[0] == (0, 33)
    assert windows[-1][1] == 80
    for (_s1, e1), (s2, _e2) in zip(windows, windows[1:]):
        assert s2 < e1  # overlap exists

    weights = temporal_blend_weights(33, fade_in=8, fade_out=8)
    assert weights.shape == (33,)
    assert weights[0] < weights[8] == pytest.approx(1.0)
    assert weights[-1] < weights[-9] == pytest.approx(1.0)


def test_composite_roi_preserves_non_mosaic_pixels_bit_exact():
    orig = _make_textured_frame(200, 240, seed=3)
    mosaic_box = BBox(80, 60, 140, 120)
    roi = BBox(40, 20, 180, 160)
    mask = mask_from_bbox(mosaic_box, 200, 240)

    # Restored ROI filled with bright constant color
    restored_roi = np.full((roi.height, roi.width, 3), 250, dtype=np.uint8)
    comp = composite_roi_into_frame(orig, restored_roi, roi, mask, dilate_px=4, feather_px=6)

    # Pixels strictly outside ROI must be 100% bit-exact identical
    assert np.array_equal(comp[:20, :, :], orig[:20, :, :])
    assert np.array_equal(comp[:, :40, :], orig[:, :40, :])
    assert np.array_equal(comp[160:, :, :], orig[160:, :, :])
    assert np.array_equal(comp[:, 180:, :], orig[:, 180:, :])

    # Center of mosaic region must be replaced by restored_roi
    assert np.all(comp[80:100, 100:120, :] == 250)


def test_demosaic_pipeline_end_to_end_preserves_audio_and_restores_mosaic(tmp_path: Path):
    # Create a 12-frame synthetic clean video + mosaiced version with audio
    clean_frames = [_make_textured_frame(192, 256, seed=10 + i) for i in range(12)]
    gt_box = BBox(64, 48, 192, 144)
    mosaiced_frames = apply_mosaic_to_frames(clean_frames, gt_box, block_size=16)

    src_mp4 = _make_video_with_audio(tmp_path / "mosaiced_with_audio.mp4", mosaiced_frames, fps=24.0)
    out_mp4 = tmp_path / "restored.mp4"

    # Mock ROI restorer that returns the ground-truth clean ROI pixels
    calls: list[tuple[int, int, int]] = []

    def fake_restorer(roi_frames: list[np.ndarray], mh: int, mw: int, fps: float, seed: int) -> list[np.ndarray]:
        calls.append((len(roi_frames), mh, mw))
        # Return clean RGB pixels matching the exact ROI size (derived from first window's ROI)
        h, w = roi_frames[0].shape[:2]
        # Replace pixelated content with uniform smooth clean signal distinguishable from mosaic
        return [np.full((h, w, 3), 200, dtype=np.uint8) for _ in roi_frames]

    pipe = DemosaicPipeline(model_dir="unused", roi_restorer=fake_restorer)
    result = pipe.restore(
        input_path=str(src_mp4),
        output_path=str(out_mp4),
        bbox="64,48,192,144",
        roi_size=256,
        window_frames=9,
        overlap_frames=4,
        mask_dilate=2,
        feather=4,
        crf=12,
    )

    assert Path(result.output_path).exists()
    assert result.total_frames == 12
    assert result.detected_frames == 12
    assert result.windows_processed >= 2  # 12 frames with window=9, overlap=4 -> 2 overlapping windows
    assert result.preserved_audio is True
    assert len(calls) == result.windows_processed

    out_info = probe_video_info(str(out_mp4))
    assert out_info.has_audio is True
    assert out_info.width == 256
    assert out_info.height == 192

    out_frames, _ = decode_video_frames_rgb(str(out_mp4))
    assert len(out_frames) == 12
    # Interior of mosaic box should now be near 200 (within minor H.264 crf=12 tolerance)
    center_mean = out_frames[6][70:120, 90:160, :].mean()
    assert abs(center_mean - 200.0) < 5.0


def test_cli_parses_demosaic_add_mosaic_and_preprocess_reference_videos():
    parser = _build_parser()

    dm_args = parser.parse_args(
        [
            "demosaic",
            "-i",
            "in.mp4",
            "-o",
            "out.mp4",
            "--lora",
            "kiyo-ltx-v1.safetensors",
            "1.0",
            "--bbox",
            "0.2,0.2,0.8,0.8",
            "--low-ram",
        ]
    )
    assert dm_args.command == "demosaic"
    assert dm_args.lora == [["kiyo-ltx-v1.safetensors", "1.0"]]
    assert dm_args.low_ram is True

    am_args = parser.parse_args(
        [
            "add-mosaic",
            "-i",
            "clean.mp4",
            "-o",
            "mosaic.mp4",
            "--bbox",
            "10,20,110,120",
            "--block-size",
            "20",
            "--mask-output",
            "mask.mp4",
        ]
    )
    assert am_args.command == "add-mosaic"
    assert am_args.block_size == 20
    assert am_args.mask_output == "mask.mp4"

    pre_args = parser.parse_args(
        [
            "preprocess",
            "-v",
            "./clean",
            "-o",
            "./data",
            "--reference-videos",
            "./mosaiced",
            "--reference-height",
            "256",
            "--reference-width",
            "256",
        ]
    )
    assert pre_args.command == "preprocess"
    assert pre_args.reference_videos == "./mosaiced"
    assert pre_args.reference_height == 256
    assert pre_args.reference_width == 256


def test_resolve_reference_videos_matches_and_errors_cleanly(tmp_path: Path):
    target_dir = tmp_path / "targets"
    ref_dir = tmp_path / "refs"
    (target_dir / "sub").mkdir(parents=True)
    (ref_dir / "sub").mkdir(parents=True)

    t1 = target_dir / "clip_a.mp4"
    t2 = target_dir / "sub" / "clip_b.mp4"
    r1 = ref_dir / "clip_a.mp4"
    r2 = ref_dir / "sub" / "clip_b.mov"  # different extension, same relative stem
    for f in (t1, t2, r1, r2):
        f.write_bytes(b"dummy")

    matched = _resolve_reference_videos([t1, t2], target_dir, ref_dir)
    assert matched == [r1, r2]

    r2.unlink()
    with pytest.raises(FileNotFoundError, match="Missing reference video"):
        _resolve_reference_videos([t1, t2], target_dir, ref_dir)


def test_bbox_from_mask_empty():
    assert bbox_from_mask(np.zeros((32, 32), dtype=np.float32)) is None


def test_streaming_demosaic_handles_three_windows_exact_frame_count(tmp_path: Path):
    """Verify rolling constant-RAM windowing across 3 overlapping windows outputs exact frame count."""
    frames = [_make_textured_frame(160, 192, seed=100 + i) for i in range(20)]
    box = BBox(40, 32, 136, 128)
    mosaiced = apply_mosaic_to_frames(frames, box, block_size=16)

    src_mp4 = tmp_path / "twenty.mp4"
    out_mp4 = tmp_path / "twenty_out.mp4"
    encode_frames_with_audio(mosaiced, str(src_mp4), fps=24.0, audio_source_path=None, crf=12)

    window_lengths: list[int] = []

    def fake_restorer(roi_frames: list[np.ndarray], _mh: int, _mw: int, _fps: float, _seed: int) -> list[np.ndarray]:
        window_lengths.append(len(roi_frames))
        h, w = roi_frames[0].shape[:2]
        return [np.full((h, w, 3), 180, dtype=np.uint8) for _ in roi_frames]

    pipe = DemosaicPipeline(model_dir="unused", roi_restorer=fake_restorer)
    res = pipe.restore(
        input_path=str(src_mp4),
        output_path=str(out_mp4),
        bbox="40,32,136,128",
        roi_size=256,
        window_frames=9,
        overlap_frames=4,
        crf=12,
    )
    # 20 frames with window=9, overlap=4 (stride=5): [0..9), [5..14), [10..19), [15..20)
    assert res.total_frames == 20
    assert res.detected_frames == 20
    assert res.windows_processed == 4
    assert window_lengths == [9, 9, 9, 5]

    out_frames, _ = decode_video_frames_rgb(str(out_mp4))
    assert len(out_frames) == 20


def test_add_mosaic_batch_directory_random_mode(tmp_path: Path):
    """Verify CLI add-mosaic batch directory synthesis with --random-mosaic + --mask-output."""
    from ltx_pipelines_mlx.cli import _cmd_add_mosaic

    in_dir = tmp_path / "clean"
    out_dir = tmp_path / "mosaiced"
    mask_dir = tmp_path / "masks"
    in_dir.mkdir()

    for name, seed in [("a.mp4", 1), ("b.mp4", 2)]:
        frames = [_make_textured_frame(128, 160, seed=seed + i) for i in range(6)]
        encode_frames_with_audio(frames, str(in_dir / name), fps=24.0, audio_source_path=None, crf=12)

    parser = _build_parser()
    args = parser.parse_args(
        [
            "add-mosaic",
            "-i",
            str(in_dir),
            "-o",
            str(out_dir),
            "--random-mosaic",
            "--blur-sigma",
            "0.5",
            "--mask-output",
            str(mask_dir),
        ]
    )
    _cmd_add_mosaic(args)

    assert (out_dir / "a.mp4").exists()
    assert (out_dir / "b.mp4").exists()
    assert (mask_dir / "a.mp4").exists()
    assert (mask_dir / "b.mp4").exists()


def test_demosaic_two_stage_aligns_model_dims_to_64(tmp_path: Path):
    """D1: two-stage demosaic must pass 64-multiple dimensions so ICLoraPipeline does not snap them."""
    frames = [_make_textured_frame(192, 256, seed=20 + i) for i in range(9)]
    box = BBox(60, 40, 150, 120)
    mosaiced = apply_mosaic_to_frames(frames, box, block_size=16)
    src_mp4 = tmp_path / "two_stage_in.mp4"
    out_mp4 = tmp_path / "two_stage_out.mp4"
    encode_frames_with_audio(mosaiced, str(src_mp4), fps=24.0, audio_source_path=None, crf=12)

    seen_dims: list[tuple[int, int]] = []

    def fake_restorer(roi_frames: list[np.ndarray], mh: int, mw: int, _fps: float, _seed: int) -> list[np.ndarray]:
        seen_dims.append((mh, mw))
        h, w = roi_frames[0].shape[:2]
        return [np.full((h, w, 3), 128, dtype=np.uint8) for _ in roi_frames]

    pipe = DemosaicPipeline(model_dir="unused", roi_restorer=fake_restorer)
    pipe.restore(
        input_path=str(src_mp4),
        output_path=str(out_mp4),
        bbox="60,40,150,120",
        roi_size=480,
        window_frames=9,
        overlap_frames=0,
        single_stage=False,
        crf=12,
    )
    assert seen_dims
    for mh, mw in seen_dims:
        assert mh % 64 == 0 and mw % 64 == 0, f"Expected 64-multiple dims for two-stage, got {mh}x{mw}"


def test_onnx_mosaic_detector_rfdetr_1indexed_and_session_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """D2 + S1: OnnxMosaicDetector skips 1-indexed background col 0 and is instantiated once across windows."""
    import json
    import sys
    import types

    onnx_file = tmp_path / "kiyo-ltx-v1-detector-b32-fp16.onnx"
    onnx_file.write_bytes(b"fake-onnx")
    meta_file = tmp_path / "kiyo-ltx-v1-detector.json"
    meta_file.write_text(json.dumps({"args": {"class_names": ["mosaic", "genital", "face_mosaic"]}}))

    init_count = 0

    class _FakeTensorMeta:
        def __init__(self, name: str, shape: list[int], dtype: str = "tensor(float16)") -> None:
            self.name = name
            self.shape = shape
            self.type = dtype

    class _FakeSession:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            nonlocal init_count
            init_count += 1

        def get_inputs(self) -> list[_FakeTensorMeta]:
            return [_FakeTensorMeta("input", [4, 3, 64, 64], "tensor(float16)")]

        def get_outputs(self) -> list[_FakeTensorMeta]:
            return [
                _FakeTensorMeta("dets", [4, 2, 4]),
                _FakeTensorMeta("labels", [4, 2, 4]),
                _FakeTensorMeta("masks", [4, 2, 16, 16]),
            ]

        def run(self, _out: object, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            batch = feeds["input"].shape[0]
            dets = np.zeros((batch, 2, 4), dtype=np.float32)
            # Query 0 has high score ONLY in col 0 (background) -> must be ignored.
            # Query 1 has high score in col 1 (foreground 'mosaic') -> must be kept.
            labels = np.full((batch, 2, 4), -10.0, dtype=np.float32)
            labels[:, 0, 0] = 8.0
            labels[:, 1, 1] = 8.0
            masks = np.full((batch, 2, 16, 16), -5.0, dtype=np.float32)
            masks[:, 0, :4, :4] = 5.0  # background query region (should stay 0)
            masks[:, 1, 8:14, 8:14] = 5.0  # foreground query region (should become 1)
            return [dets, labels, masks]

    class _FakeSessionOptions:
        log_severity_level = 0

    fake_ort = types.SimpleNamespace(InferenceSession=_FakeSession, SessionOptions=_FakeSessionOptions)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    frames = [_make_textured_frame(128, 128, seed=30 + i) for i in range(14)]
    src_mp4 = tmp_path / "onnx_in.mp4"
    out_mp4 = tmp_path / "onnx_out.mp4"
    encode_frames_with_audio(frames, str(src_mp4), fps=24.0, audio_source_path=None, crf=12)

    def passthrough(roi_frames: list[np.ndarray], _mh: int, _mw: int, _fps: float, _seed: int) -> list[np.ndarray]:
        return roi_frames

    pipe = DemosaicPipeline(model_dir="unused", roi_restorer=passthrough)
    res = pipe.restore(
        input_path=str(src_mp4),
        output_path=str(out_mp4),
        detector="onnx",
        detector_onnx=str(onnx_file),
        window_frames=9,
        overlap_frames=4,
        crf=12,
    )
    assert res.total_frames == 14
    assert res.detected_frames == 14
    assert res.windows_processed == 2
    assert init_count == 1, f"Expected ONNX session to be compiled once across windows, got {init_count}"


def test_onnx_mosaic_detector_semantic_and_box_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """S1: verify single-output semantic mask and 2-output box detector branches."""
    import sys
    import types

    from ltx_pipelines_mlx.demosaic_utils import detect_mosaic_mask_onnx

    onnx_file = tmp_path / "generic.onnx"
    onnx_file.write_bytes(b"fake")

    class _Meta:
        def __init__(self, name: str, shape: list[int]) -> None:
            self.name = name
            self.shape = shape
            self.type = "tensor(float32)"

    class _SemanticSession:
        def __init__(self, *_a: object, **_kw: object) -> None:
            pass

        def get_inputs(self) -> list[_Meta]:
            return [_Meta("x", [1, 3, 32, 32])]

        def get_outputs(self) -> list[_Meta]:
            return [_Meta("mask", [1, 1, 32, 32])]

        def run(self, _o: object, _f: dict[str, np.ndarray]) -> list[np.ndarray]:
            m = np.zeros((1, 1, 32, 32), dtype=np.float32)
            m[0, 0, 8:24, 8:24] = 0.9
            return [m]

    class _BoxSession:
        def __init__(self, *_a: object, **_kw: object) -> None:
            pass

        def get_inputs(self) -> list[_Meta]:
            return [_Meta("x", [1, 3, 32, 32])]

        def get_outputs(self) -> list[_Meta]:
            return [_Meta("boxes", [1, 1, 4]), _Meta("scores", [1, 1])]

        def run(self, _o: object, _f: dict[str, np.ndarray]) -> list[np.ndarray]:
            boxes = np.array([[[0.25, 0.25, 0.75, 0.75]]], dtype=np.float32)
            scores = np.array([[0.9]], dtype=np.float32)
            return [boxes, scores]

    class _Opts:
        log_severity_level = 0

    frame = _make_textured_frame(64, 64, seed=1)

    monkeypatch.setitem(
        sys.modules, "onnxruntime", types.SimpleNamespace(InferenceSession=_SemanticSession, SessionOptions=_Opts)
    )
    sem_masks = detect_mosaic_mask_onnx([frame], str(onnx_file))
    assert sem_masks[0].shape == (64, 64)
    assert sem_masks[0][32, 32] == 1.0 and sem_masks[0][0, 0] == 0.0

    monkeypatch.setitem(
        sys.modules, "onnxruntime", types.SimpleNamespace(InferenceSession=_BoxSession, SessionOptions=_Opts)
    )
    box_masks = detect_mosaic_mask_onnx([frame], str(onnx_file))
    assert box_masks[0].shape == (64, 64)
    assert box_masks[0][32, 32] == 1.0 and box_masks[0][0, 0] == 0.0


def test_demosaic_prompt_embeddings_and_ic_lora_keep_models_loaded(tmp_path: Path):
    """D3 + S2: prompt embeddings load/cache cleanly, windows keep DiT loaded, and restore() frees it after."""
    import mlx.core as mx

    emb_path = tmp_path / "prompt.safetensors"
    mx.save_safetensors(str(emb_path), {"video_encoding": mx.ones((4, 3840), dtype=mx.float32)})

    pipe = DemosaicPipeline(model_dir="unused", low_memory=True)
    v_emb, a_emb = pipe._get_or_encode_prompt("ignored", prompt_embeddings_path=str(emb_path))
    assert v_emb.shape == (1, 4, 3840)
    assert a_emb.shape == (1, 4, 2048)
    # Cached hit returns identical objects
    v2, a2 = pipe._get_or_encode_prompt("ignored", prompt_embeddings_path=str(emb_path))
    assert v2 is v_emb and a2 is a_emb

    # Stub ICLoraPipeline to verify keep_models_loaded=True and post-restore cleanup
    recorded_kwargs: list[dict[str, object]] = []

    class _FakePromptEncoder:
        freed = 0

        def free(self) -> None:
            self.freed += 1

    class _FakeImageConditioner:
        freed = 0

        def free(self) -> None:
            self.freed += 1

    class _FakeICLora:
        def __init__(self) -> None:
            self.dit: object = object()
            self._loras_fused = True
            self.upsampler: object = object()
            self._loaded = True
            self.prompt_encoder = _FakePromptEncoder()
            self.image_conditioner = _FakeImageConditioner()

        def generate_and_save(self, **kwargs: object) -> str:
            recorded_kwargs.append(kwargs)
            out_path = str(kwargs["output_path"])
            h, w = int(kwargs["height"]), int(kwargs["width"])
            n = int(kwargs["num_frames"])
            fps = float(kwargs["frame_rate"])
            dummy = [np.full((h, w, 3), 150, dtype=np.uint8) for _ in range(n)]
            encode_frames_with_audio(dummy, out_path, fps=fps, audio_source_path=None, crf=12)
            return out_path

    fake_ic = _FakeICLora()
    pipe._ic_lora = fake_ic  # type: ignore[assignment]

    frames = [_make_textured_frame(128, 160, seed=40 + i) for i in range(12)]
    src_mp4 = tmp_path / "in_ic.mp4"
    out_mp4 = tmp_path / "out_ic.mp4"
    encode_frames_with_audio(frames, str(src_mp4), fps=24.0, audio_source_path=None, crf=12)

    pipe.restore(
        input_path=str(src_mp4),
        output_path=str(out_mp4),
        bbox="32,32,96,96",
        roi_size=128,
        window_frames=9,
        overlap_frames=4,
        prompt_embeddings_path=str(emb_path),
        crf=12,
    )
    assert len(recorded_kwargs) == 2
    assert all(kw["keep_models_loaded"] is True for kw in recorded_kwargs)
    assert fake_ic.dit is None
    assert fake_ic._loras_fused is False
    assert fake_ic._loaded is False


def test_preprocess_dataset_keeps_target_and_reference_latents_paired(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """S3: failed target or reference clip encodes must not leave orphaned latents in either directory."""
    import ltx_trainer_mlx.preprocess as pre_mod

    targets = tmp_path / "targets"
    refs = tmp_path / "refs"
    out = tmp_path / "out"
    model_dir = tmp_path / "model"
    targets.mkdir()
    refs.mkdir()
    model_dir.mkdir()
    for name in ("clip_0.mp4", "clip_1.mp4", "clip_2.mp4"):
        (targets / name).write_bytes(b"t")
        (refs / name).write_bytes(b"r")

    monkeypatch.setattr(pre_mod, "_encode_all_captions", lambda **_kw: None)

    class _DummyVae:
        def freeze(self) -> None:
            pass

    import ltx_trainer_mlx.model_loader as ml_mod

    monkeypatch.setattr(ml_mod, "load_video_vae_encoder", lambda **_kw: _DummyVae())

    def fake_encode_single(video_file: Path, output_path: Path, **_kw: object) -> None:
        # Fail clip_0 on target side and clip_2 on reference side
        if video_file.parent == targets and video_file.name == "clip_0.mp4":
            raise RuntimeError("corrupt target")
        if video_file.parent == refs and video_file.name == "clip_2.mp4":
            raise RuntimeError("corrupt ref")
        output_path.write_bytes(b"ok")

    monkeypatch.setattr(pre_mod, "_encode_single_video", fake_encode_single)

    pre_mod.preprocess_dataset(
        videos_dir=str(targets),
        output_dir=str(out),
        model_dir=str(model_dir),
        reference_videos_dir=str(refs),
    )

    latents = sorted(p.name for p in (out / ".precomputed" / "latents").glob("*.safetensors"))
    ref_latents = sorted(p.name for p in (out / ".precomputed" / "reference_latents").glob("*.safetensors"))
    assert latents == ["latent_0001.safetensors"]
    assert ref_latents == ["latent_0001.safetensors"]
