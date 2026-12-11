"""Utilities for video mosaic detection, tracking, ROI cropping, windowing, and compositing.

Designed to run on NumPy, SciPy, Pillow, and ffmpeg (all declared runtime
dependencies of ``ltx-pipelines-mlx``). An optional ONNX detector backend
is supported when ``onnxruntime`` (``ltx-2-mlx[demosaic]``) is installed and
``detector_onnx`` is supplied.
"""

from __future__ import annotations

import logging
import math
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from ltx_core_mlx.utils.ffmpeg import VideoInfo, find_ffmpeg, probe_video_info

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BBox:
    """Axis-aligned pixel bounding box ``[x1, y1, x2, y2)``."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    def clamp(self, frame_width: int, frame_height: int) -> BBox:
        x1 = max(0, min(self.x1, frame_width))
        y1 = max(0, min(self.y1, frame_height))
        x2 = max(x1, min(self.x2, frame_width))
        y2 = max(y1, min(self.y2, frame_height))
        return BBox(x1, y1, x2, y2)

    def union(self, other: BBox) -> BBox:
        return BBox(
            min(self.x1, other.x1),
            min(self.y1, other.y1),
            max(self.x2, other.x2),
            max(self.y2, other.y2),
        )


def parse_bbox(spec: str, frame_width: int, frame_height: int) -> BBox:
    """Parse ``"x1,y1,x2,y2"`` in pixel or normalized ``[0, 1]`` coordinates."""
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected bbox as 'x1,y1,x2,y2', got {spec!r}")
    vals = [float(p) for p in parts]
    # Treat all-values-in-[0, 1] with x2 <= 1 and y2 <= 1 as normalized coordinates
    if all(0.0 <= v <= 1.0 for v in vals) and vals[2] <= 1.0 and vals[3] <= 1.0:
        x1 = round(vals[0] * frame_width)
        y1 = round(vals[1] * frame_height)
        x2 = round(vals[2] * frame_width)
        y2 = round(vals[3] * frame_height)
    else:
        x1, y1, x2, y2 = (round(v) for v in vals)
    box = BBox(x1, y1, x2, y2).clamp(frame_width, frame_height)
    if box.area == 0:
        raise ValueError(f"Parsed bbox has zero area inside {frame_width}x{frame_height}: {spec!r}")
    return box


def snap_to_multiple(value: int, multiple: int = 32, minimum: int = 64) -> int:
    """Round ``value`` to the nearest positive multiple of ``multiple``."""
    snapped = max(minimum, round(value / multiple) * multiple)
    return snapped


def bbox_from_mask(mask: np.ndarray, threshold: float = 0.5) -> BBox | None:
    """Return the tight bounding box of pixels ``>= threshold`` in a 2D mask."""
    ys, xs = np.nonzero(mask >= threshold)
    if ys.size == 0:
        return None
    return BBox(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def mask_from_bbox(bbox: BBox, frame_height: int, frame_width: int) -> np.ndarray:
    """Create a float32 ``(H, W)`` binary mask with 1.0 inside ``bbox``."""
    b = bbox.clamp(frame_width, frame_height)
    mask = np.zeros((frame_height, frame_width), dtype=np.float32)
    mask[b.y1 : b.y2, b.x1 : b.x2] = 1.0
    return mask


# ---------------------------------------------------------------------------
# Automatic Mosaic Detection
# ---------------------------------------------------------------------------


def detect_mosaic_mask_grid(
    frame_rgb: np.ndarray,
    *,
    min_block_size: int = 6,
    max_block_size: int = 48,
    flat_threshold: float = 2.5,
    edge_threshold: float = 10.0,
    min_area: int = 256,
) -> np.ndarray:
    """Detect rectangular block-mosaic regions in a single RGB frame.

    Block pixelation creates regions where:
    1. Most interior pixel-to-pixel differences are near zero (flat plateaus).
    2. Transitions occur as **1-pixel-wide isolated step edges** flanked by flat
       plateaus on both sides, running continuously along straight horizontal
       and vertical grid lines (unlike natural edges or bokeh gradients, which
       are multi-pixel ramps).

    This pure NumPy/SciPy detector requires no external weights and works well
    for standard pixelation mosaics (block sizes ~6-48 px). For heavily blurred
    or stylized mosaics, supply ``--detector-onnx`` or an external ``--mask``.

    Args:
        frame_rgb: ``(H, W, 3)`` uint8 RGB image.
        min_block_size: Minimum expected mosaic block width in pixels.
        max_block_size: Maximum expected mosaic block width in pixels.
        flat_threshold: Max channel-averaged pixel diff considered "flat".
        edge_threshold: Min channel-averaged pixel diff considered a "step edge".
        min_area: Minimum connected-component area in pixels to keep.

    Returns:
        ``(H, W)`` float32 mask in ``{0.0, 1.0}``.
    """
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB frame, got {frame_rgb.shape}")

    h, w, _ = frame_rgb.shape
    img = frame_rgb.astype(np.float32)

    # Channel-averaged horizontal and vertical finite differences
    dx = np.zeros((h, w), dtype=np.float32)
    dy = np.zeros((h, w), dtype=np.float32)
    dx[:, 1:] = np.abs(img[:, 1:, :] - img[:, :-1, :]).mean(axis=2)
    dy[1:, :] = np.abs(img[1:, :, :] - img[:-1, :, :]).mean(axis=2)

    # Flat interior pixels
    is_flat = (dx <= flat_threshold) & (dy <= flat_threshold)

    # Strict 1-pixel-wide isolated step edges: sharp jump at pixel i with flat
    # plateaus at i-1 and i+1 (rejects smooth bokeh/natural multi-pixel ramps).
    iso_v_edge = np.zeros((h, w), dtype=bool)
    iso_v_edge[:, 1:-1] = (
        (dx[:, 1:-1] >= edge_threshold) & (dx[:, :-2] <= flat_threshold) & (dx[:, 2:] <= flat_threshold)
    )
    iso_h_edge = np.zeros((h, w), dtype=bool)
    iso_h_edge[1:-1, :] = (
        (dy[1:-1, :] >= edge_threshold) & (dy[:-2, :] <= flat_threshold) & (dy[2:, :] <= flat_threshold)
    )

    # Require straight line continuity along each block border (at least 3 px straight)
    line_len = max(3, min(7, min_block_size // 2))
    v_line = ndimage.uniform_filter1d(iso_v_edge.astype(np.float32), size=line_len, axis=0, mode="constant") >= 0.65
    h_line = ndimage.uniform_filter1d(iso_h_edge.astype(np.float32), size=line_len, axis=1, mode="constant") >= 0.65

    is_diag_grad = (dx >= edge_threshold) & (dy >= edge_threshold)

    # Evaluate local statistics over a window covering ~1.5-2 mosaic blocks
    win = max(17, min(33, round(max_block_size * 0.65) | 1))
    flat_density = ndimage.uniform_filter(is_flat.astype(np.float32), size=win, mode="reflect")
    v_density = ndimage.uniform_filter(v_line.astype(np.float32), size=win, mode="reflect")
    h_density = ndimage.uniform_filter(h_line.astype(np.float32), size=win, mode="reflect")
    diag_density = ndimage.uniform_filter(is_diag_grad.astype(np.float32), size=win, mode="reflect")

    # A block mosaic patch has:
    # - high flat interior fraction (>= 0.50)
    # - straight isolated vertical AND horizontal step-edges
    # - strong axis-aligned dominance over diagonal gradients
    min_edge_dens = 1.0 / (max_block_size * 2.5)
    max_edge_dens = 1.0 / max(2, min_block_size - 1)

    axis_edge = np.minimum(v_density, h_density)
    total_axis = v_density + h_density
    axis_ratio = total_axis / (total_axis + diag_density * 2.5 + 1e-6)

    candidate = (
        (flat_density >= 0.50)
        & (axis_edge >= min_edge_dens)
        & (v_density <= max_edge_dens)
        & (h_density <= max_edge_dens)
        & (axis_ratio >= 0.60)
    )

    if not np.any(candidate):
        return np.zeros((h, w), dtype=np.float32)

    # Morphological cleanup: close block gaps, fill holes, and recover the half-window
    # border margin eroded by the sliding filter
    close_size = max(5, min(25, min_block_size * 2 + 1))
    cleaned = ndimage.binary_closing(candidate, structure=np.ones((close_size, close_size), dtype=bool))
    cleaned = ndimage.binary_fill_holes(cleaned)
    expand_size = max(5, min(17, (win // 2) | 1))
    cleaned = ndimage.binary_dilation(cleaned, structure=np.ones((expand_size, expand_size), dtype=bool))

    # Filter out small connected components
    labeled, num_features = ndimage.label(cleaned)
    if num_features == 0:
        return np.zeros((h, w), dtype=np.float32)

    counts = np.bincount(labeled.ravel())
    keep = counts >= min_area
    keep[0] = False
    mask = keep[labeled].astype(np.float32)
    return mask


class OnnxMosaicDetector:
    """Reusable ONNX mosaic detector that compiles and caches ``ort.InferenceSession`` once.

    Supports:
    - RF-DETR instance-segmentation exports such as ``kiyo-ltx-v1-detector-b32-fp16.onnx``
      (fixed or dynamic batch ``[B, 3, H, W]`` with ImageNet normalization and 3 outputs:
      ``dets [B, Q, 4]``, ``labels [B, Q, C]``, ``masks [B, Q, Hm, Wm]``).
    - Single-output semantic segmentation masks ``[B, 1, H, W]`` / ``[B, H, W]``.
    - Generic 2-output box detectors ``(boxes, scores)``.

    Args:
        onnx_path: Path to the ``.onnx`` detector file.
        score_threshold: Minimum foreground probability to mark a detection.
        class_indices: Optional explicit foreground class column indices for
            multi-class RF-DETR outputs. When ``None`` and a sibling
            ``*-detector.json`` lists ``N`` ``class_names`` with ``C == N + 1``,
            column ``0`` is treated as the 1-indexed background slot and columns
            ``1..N`` are scored.
    """

    def __init__(
        self,
        onnx_path: str,
        *,
        score_threshold: float = 0.35,
        class_indices: Sequence[int] | None = None,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as err:
            raise ImportError(
                "onnxruntime is required for --detector-onnx. Install it with: uv pip install onnxruntime"
            ) from err

        model_file = Path(onnx_path)
        if not model_file.exists():
            raise FileNotFoundError(f"ONNX detector model not found: {onnx_path}")

        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3  # suppress noisy ORT constant-folding warnings
        self._session = ort.InferenceSession(
            str(model_file),
            sess_options=sess_opts,
            providers=["CoreMLExecutionProvider", "CPUExecutionProvider"],
        )
        self.score_threshold = float(score_threshold)
        self._class_indices = tuple(class_indices) if class_indices is not None else None
        self._sibling_class_count = self._probe_sibling_class_count(model_file)

        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        inp_shape = inp.shape  # e.g. [32, 3, 384, 384] or ['batch', 3, 640, 640]
        self._batch_size = (
            int(inp_shape[0]) if len(inp_shape) >= 1 and isinstance(inp_shape[0], int) and inp_shape[0] > 0 else 1
        )
        self._in_h = int(inp_shape[2]) if len(inp_shape) >= 4 and isinstance(inp_shape[2], int) else 384
        self._in_w = int(inp_shape[3]) if len(inp_shape) >= 4 and isinstance(inp_shape[3], int) else 384
        self._in_dtype = np.float16 if "float16" in str(inp.type).lower() else np.float32

        out_names = [o.name for o in self._session.get_outputs()]
        self._is_rfdetr_seg = len(out_names) >= 3 and ("masks" in out_names or "dets" in out_names)
        self._mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[None, None, :]
        self._std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[None, None, :]

    @staticmethod
    def _probe_sibling_class_count(model_file: Path) -> int | None:
        """Read ``args.class_names`` from a sibling RF-DETR metadata JSON if present."""
        import json

        candidates = [
            model_file.with_suffix(".json"),
            *sorted(model_file.parent.glob("*-detector.json")),
        ]
        for cand in candidates:
            if not cand.is_file():
                continue
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                names = data.get("args", {}).get("class_names")
                if isinstance(names, list) and names:
                    return len(names)
            except Exception:
                continue
        return None

    def _foreground_probs(self, probs: np.ndarray) -> np.ndarray:
        """Select foreground class columns from ``(Q, C)`` RF-DETR probabilities."""
        num_cols = probs.shape[-1]
        if self._class_indices is not None:
            valid = [c for c in self._class_indices if 0 <= c < num_cols]
            if valid:
                return probs[:, valid]
        if self._sibling_class_count is not None and num_cols == self._sibling_class_count + 1:
            # 1-indexed RF-DETR export: col 0 is background/no-object, cols 1..N are foreground.
            return probs[:, 1:]
        return probs

    def detect(self, frames_rgb: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Run detection over ``frames_rgb`` reusing the cached ONNX session."""
        if not frames_rgb:
            return []

        masks: list[np.ndarray] = []
        n_total = len(frames_rgb)
        batch_size = self._batch_size
        in_h, in_w = self._in_h, self._in_w

        for start in range(0, n_total, batch_size):
            chunk = list(frames_rgb[start : start + batch_size])
            real_len = len(chunk)

            batch_arr = np.zeros((batch_size, 3, in_h, in_w), dtype=self._in_dtype)
            for bi, frame in enumerate(chunk):
                resized = (
                    np.array(Image.fromarray(frame).resize((in_w, in_h), Image.BILINEAR), dtype=np.float32) / 255.0
                )
                if self._is_rfdetr_seg:
                    resized = (resized - self._mean) / self._std
                batch_arr[bi] = np.transpose(resized, (2, 0, 1)).astype(self._in_dtype)

            outputs = self._session.run(None, {self._input_name: batch_arr})

            for bi in range(real_len):
                h, w = chunk[bi].shape[:2]
                mask = np.zeros((h, w), dtype=np.float32)

                if self._is_rfdetr_seg:
                    # outputs: dets [B, Q, 4], labels [B, Q, C], masks [B, Q, Hm, Wm]
                    labels_logits = np.asarray(outputs[1][bi], dtype=np.float32)  # (Q, C)
                    seg_logits = np.asarray(outputs[2][bi], dtype=np.float32)  # (Q, Hm, Wm)
                    probs = 1.0 / (1.0 + np.exp(-np.clip(labels_logits, -20.0, 20.0)))
                    fg_probs = self._foreground_probs(probs)
                    max_scores = fg_probs.max(axis=-1)
                    keep_q = np.nonzero(max_scores >= self.score_threshold)[0]
                    if keep_q.size > 0:
                        combined = np.zeros(seg_logits.shape[1:], dtype=np.float32)
                        for q in keep_q:
                            combined = np.maximum(combined, (seg_logits[q] > 0.0).astype(np.float32))
                        if combined.max() > 0.0:
                            m_img = Image.fromarray((combined * 255.0).astype(np.uint8)).resize((w, h), Image.BILINEAR)
                            mask = (np.array(m_img, dtype=np.float32) / 255.0 >= 0.5).astype(np.float32)
                else:
                    out0 = np.asarray(outputs[0][bi])
                    if out0.ndim in (2, 3) and out0.shape[-1] == in_w and out0.shape[-2] == in_h:
                        prob = out0.reshape(in_h, in_w).astype(np.float32)
                        if prob.min() < 0.0 or prob.max() > 1.0:
                            prob = 1.0 / (1.0 + np.exp(-np.clip(prob, -20.0, 20.0)))
                        prob_img = Image.fromarray((prob * 255.0).astype(np.uint8)).resize((w, h), Image.BILINEAR)
                        mask = (np.array(prob_img, dtype=np.float32) / 255.0 >= self.score_threshold).astype(np.float32)
                    elif len(outputs) >= 2:
                        boxes = np.asarray(outputs[0][bi]).reshape(-1, 4)
                        scores = np.asarray(outputs[1][bi]).reshape(-1)
                        for box_vals, score in zip(boxes, scores):
                            if float(score) < self.score_threshold:
                                continue
                            bx1, by1, bx2, by2 = (float(v) for v in box_vals)
                            if max(bx1, by1, bx2, by2) <= 1.5:
                                bx1, bx2 = bx1 * w, bx2 * w
                                by1, by2 = by1 * h, by2 * h
                            else:
                                bx1, bx2 = bx1 * (w / in_w), bx2 * (w / in_w)
                                by1, by2 = by1 * (h / in_h), by2 * (h / in_h)
                            b = BBox(round(bx1), round(by1), round(bx2), round(by2)).clamp(w, h)
                            if b.area > 0:
                                mask[b.y1 : b.y2, b.x1 : b.x2] = 1.0
                masks.append(mask)
        return masks

    def close(self) -> None:
        self._session = None

    def __enter__(self) -> OnnxMosaicDetector:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def detect_mosaic_mask_onnx(
    frames_rgb: Sequence[np.ndarray],
    onnx_path: str,
    *,
    score_threshold: float = 0.35,
    class_indices: Sequence[int] | None = None,
) -> list[np.ndarray]:
    """One-shot wrapper around :class:`OnnxMosaicDetector`."""
    if not frames_rgb:
        return []
    with OnnxMosaicDetector(onnx_path, score_threshold=score_threshold, class_indices=class_indices) as detector:
        return detector.detect(frames_rgb)


# ---------------------------------------------------------------------------
# Tracking, Smoothing, ROI Cropping & Temporal Windowing
# ---------------------------------------------------------------------------


def track_and_smooth_boxes(
    boxes: Sequence[BBox | None],
    frame_width: int,
    frame_height: int,
    *,
    max_gap: int = 8,
    smooth_radius: int = 3,
) -> list[BBox | None]:
    """Interpolate short detection gaps and temporally smooth bounding boxes."""
    n = len(boxes)
    if n == 0:
        return []

    filled: list[BBox | None] = list(boxes)

    # 1. Linear interpolation across short missing gaps
    i = 0
    while i < n:
        if filled[i] is not None:
            i += 1
            continue
        gap_start = i
        while i < n and filled[i] is None:
            i += 1
        gap_end = i  # exclusive
        gap_len = gap_end - gap_start
        if gap_len <= max_gap and gap_start > 0 and gap_end < n:
            left = filled[gap_start - 1]
            right = filled[gap_end]
            assert left is not None and right is not None
            for k in range(gap_len):
                t = (k + 1) / (gap_len + 1)
                filled[gap_start + k] = BBox(
                    round(left.x1 * (1 - t) + right.x1 * t),
                    round(left.y1 * (1 - t) + right.y1 * t),
                    round(left.x2 * (1 - t) + right.x2 * t),
                    round(left.y2 * (1 - t) + right.y2 * t),
                ).clamp(frame_width, frame_height)

    if smooth_radius <= 0:
        return filled

    # 2. Temporal moving-average smoothing of (x1, y1, x2, y2) over active neighbors
    smoothed: list[BBox | None] = [None] * n
    for idx in range(n):
        if filled[idx] is None:
            continue
        lo = max(0, idx - smooth_radius)
        hi = min(n, idx + smooth_radius + 1)
        neighbors = [b for b in filled[lo:hi] if b is not None]
        x1 = round(sum(b.x1 for b in neighbors) / len(neighbors))
        y1 = round(sum(b.y1 for b in neighbors) / len(neighbors))
        x2 = round(sum(b.x2 for b in neighbors) / len(neighbors))
        y2 = round(sum(b.y2 for b in neighbors) / len(neighbors))
        smoothed[idx] = BBox(x1, y1, x2, y2).clamp(frame_width, frame_height)

    return smoothed


def compute_window_roi(
    boxes: Sequence[BBox | None],
    frame_width: int,
    frame_height: int,
    *,
    context_scale: float = 2.0,
    min_crop_size: int = 128,
) -> BBox | None:
    """Compute a single stable ROI crop box covering all active boxes in a window.

    Adds surrounding context (``context_scale >= 1.0``) so the diffusion model
    sees clean neighboring texture, lighting, and motion cues around the mosaic.
    """
    active = [b for b in boxes if b is not None and b.area > 0]
    if not active:
        return None

    union_box = active[0]
    for b in active[1:]:
        union_box = union_box.union(b)

    cx = union_box.cx
    cy = union_box.cy
    crop_w = max(min_crop_size, round(union_box.width * max(1.0, context_scale)))
    crop_h = max(min_crop_size, round(union_box.height * max(1.0, context_scale)))

    # Clamp crop dimensions to frame bounds
    crop_w = min(crop_w, frame_width)
    crop_h = min(crop_h, frame_height)

    x1 = round(cx - crop_w / 2.0)
    y1 = round(cy - crop_h / 2.0)
    x1 = max(0, min(x1, frame_width - crop_w))
    y1 = max(0, min(y1, frame_height - crop_h))
    return BBox(x1, y1, x1 + crop_w, y1 + crop_h).clamp(frame_width, frame_height)


def compute_roi_model_dims(
    roi: BBox,
    *,
    target_long_side: int = 512,
    multiple: int = 32,
) -> tuple[int, int]:
    """Compute ``(model_height, model_width)`` divisible by ``multiple`` preserving ROI aspect."""
    rw = max(1, roi.width)
    rh = max(1, roi.height)
    scale = target_long_side / max(rw, rh)
    model_w = snap_to_multiple(round(rw * scale), multiple=multiple, minimum=64)
    model_h = snap_to_multiple(round(rh * scale), multiple=multiple, minimum=64)
    return model_h, model_w


def compute_temporal_windows(
    total_frames: int,
    window_frames: int = 33,
    overlap_frames: int = 8,
) -> list[tuple[int, int]]:
    """Split ``total_frames`` into overlapping ``(start, end)`` windows.

    ``window_frames`` should satisfy ``(window_frames - 1) % 8 == 0`` for LTX-2.
    For clips shorter than ``window_frames``, returns a single ``(0, total_frames)``
    window (the caller pads/snaps the last chunk to ``8k+1`` before inference and
    slices back to ``end - start``).
    """
    if total_frames <= 0:
        return []
    if window_frames < 9:
        raise ValueError(f"window_frames must be >= 9, got {window_frames}")
    if overlap_frames < 0 or overlap_frames >= window_frames:
        raise ValueError(f"overlap_frames must be in [0, {window_frames - 1}], got {overlap_frames}")

    if total_frames <= window_frames:
        return [(0, total_frames)]

    stride = window_frames - overlap_frames
    windows: list[tuple[int, int]] = []
    start = 0
    while start < total_frames:
        end = min(total_frames, start + window_frames)
        if end - start < window_frames and start > 0:
            start = max(0, total_frames - window_frames)
            end = total_frames
            if not windows or windows[-1] != (start, end):
                windows.append((start, end))
            break
        windows.append((start, end))
        if end >= total_frames:
            break
        start += stride
    return windows


def temporal_blend_weights(
    window_len: int,
    *,
    fade_in: int,
    fade_out: int,
) -> np.ndarray:
    """Linear ramp weights in ``(0, 1]`` for smooth cross-fading across overlapping windows."""
    w = np.ones(window_len, dtype=np.float32)
    if fade_in > 0:
        fi = min(fade_in, window_len)
        w[:fi] = np.linspace(1.0 / (fi + 1), 1.0, fi, dtype=np.float32)
    if fade_out > 0:
        fo = min(fade_out, window_len)
        w[-fo:] = np.minimum(w[-fo:], np.linspace(1.0, 1.0 / (fo + 1), fo, dtype=np.float32))
    return w


# ---------------------------------------------------------------------------
# Soft Feathered Compositing
# ---------------------------------------------------------------------------


def feather_mask(
    mask: np.ndarray,
    *,
    dilate_px: int = 8,
    feather_px: int = 12,
) -> np.ndarray:
    """Dilate and Gaussian-feather a 2D ``[0, 1]`` mask for seamless ROI blending."""
    m = np.clip(mask.astype(np.float32), 0.0, 1.0)
    if dilate_px > 0:
        size = dilate_px * 2 + 1
        y, x = np.ogrid[-dilate_px : dilate_px + 1, -dilate_px : dilate_px + 1]
        disk = (x * x + y * y) <= (dilate_px * dilate_px)
        m = ndimage.binary_dilation(m >= 0.5, structure=disk).astype(np.float32)
        _ = size
    if feather_px > 0:
        sigma = max(0.5, feather_px / 2.5)
        m = ndimage.gaussian_filter(m, sigma=sigma, mode="nearest")
        m = np.clip(m, 0.0, 1.0)
    return m


def composite_roi_into_frame(
    orig_frame: np.ndarray,
    restored_roi: np.ndarray,
    roi: BBox,
    frame_mask: np.ndarray,
    *,
    dilate_px: int = 8,
    feather_px: int = 12,
) -> np.ndarray:
    """Blend ``restored_roi`` back onto ``orig_frame`` strictly within ``frame_mask``.

    Pixels where the feathered mask is ``0.0`` remain bit-exact copies of
    ``orig_frame``.
    """
    out = orig_frame.copy()
    if roi.area == 0:
        return out

    # Resize restored ROI back to exact crop dimensions if needed
    if restored_roi.shape[0] != roi.height or restored_roi.shape[1] != roi.width:
        restored_resized = np.array(
            Image.fromarray(restored_roi).resize((roi.width, roi.height), Image.BICUBIC),
            dtype=np.float32,
        )
    else:
        restored_resized = restored_roi.astype(np.float32)

    roi_mask = frame_mask[roi.y1 : roi.y2, roi.x1 : roi.x2]
    alpha = feather_mask(roi_mask, dilate_px=dilate_px, feather_px=feather_px)
    # Zero out tiny Gaussian tail so untouched background pixels stay bit-exact
    alpha = np.where(alpha < 1e-3, 0.0, alpha)[..., None]

    orig_patch = out[roi.y1 : roi.y2, roi.x1 : roi.x2].astype(np.float32)
    blended = orig_patch * (1.0 - alpha) + restored_resized * alpha
    # Preserve exact uint8 original wherever alpha == 0
    zero_mask = alpha == 0.0
    blended_u8 = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    out[roi.y1 : roi.y2, roi.x1 : roi.x2] = np.where(zero_mask, out[roi.y1 : roi.y2, roi.x1 : roi.x2], blended_u8)
    return out


# ---------------------------------------------------------------------------
# Synthetic Mosaic Degradation (for testing & V2V training data generation)
# ---------------------------------------------------------------------------


def apply_mosaic_to_frame(
    frame_rgb: np.ndarray,
    bbox: BBox,
    *,
    block_size: int = 16,
    blur_sigma: float = 0.0,
) -> np.ndarray:
    """Apply rectangular pixelation mosaic (and optional Gaussian blur) inside ``bbox``."""
    if block_size < 2:
        raise ValueError(f"block_size must be >= 2, got {block_size}")
    h, w = frame_rgb.shape[:2]
    b = bbox.clamp(w, h)
    out = frame_rgb.copy()
    if b.area == 0:
        return out

    patch = out[b.y1 : b.y2, b.x1 : b.x2]
    ph, pw = patch.shape[:2]
    small_w = max(1, math.ceil(pw / block_size))
    small_h = max(1, math.ceil(ph / block_size))
    down = Image.fromarray(patch).resize((small_w, small_h), Image.BOX)
    up = np.array(down.resize((pw, ph), Image.NEAREST), dtype=np.float32)
    if blur_sigma > 0.0:
        for c in range(3):
            up[:, :, c] = ndimage.gaussian_filter(up[:, :, c], sigma=blur_sigma, mode="nearest")
    out[b.y1 : b.y2, b.x1 : b.x2] = np.clip(np.round(up), 0, 255).astype(np.uint8)
    return out


def apply_mosaic_to_frames(
    frames_rgb: Sequence[np.ndarray],
    bbox: BBox,
    *,
    block_size: int = 16,
    blur_sigma: float = 0.0,
) -> list[np.ndarray]:
    """Apply rectangular pixelation mosaic to a sequence of RGB frames."""
    return [apply_mosaic_to_frame(f, bbox, block_size=block_size, blur_sigma=blur_sigma) for f in frames_rgb]


def random_mosaic_bbox(
    frame_width: int,
    frame_height: int,
    rng: np.random.Generator,
    *,
    min_frac: float = 0.15,
    max_frac: float = 0.55,
) -> BBox:
    """Sample a random mosaic bounding box inside the frame for training-pair synthesis."""
    bw = max(32, round(frame_width * float(rng.uniform(min_frac, max_frac))))
    bh = max(32, round(frame_height * float(rng.uniform(min_frac, max_frac))))
    bw = min(bw, frame_width)
    bh = min(bh, frame_height)
    x1 = int(rng.integers(0, max(1, frame_width - bw + 1)))
    y1 = int(rng.integers(0, max(1, frame_height - bh + 1)))
    return BBox(x1, y1, x1 + bw, y1 + bh).clamp(frame_width, frame_height)


# ---------------------------------------------------------------------------
# Video I/O helpers (ffmpeg pipes + lossless audio muxing)
# ---------------------------------------------------------------------------


def decode_video_frames_rgb(
    video_path: str,
    *,
    max_frames: int | None = None,
) -> tuple[list[np.ndarray], VideoInfo]:
    """Decode all (or up to ``max_frames``) RGB uint8 frames from a video via ffmpeg."""
    info = probe_video_info(video_path)
    width = int(info.width)
    height = int(info.height)
    ffmpeg = find_ffmpeg()

    cmd = [ffmpeg, "-v", "error", "-i", str(video_path)]
    if max_frames is not None:
        cmd.extend(["-vframes", str(max_frames)])
    cmd.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    frame_bytes = width * height * 3
    frames: list[np.ndarray] = []
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            frames.append(np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3).copy())
    finally:
        proc.stdout.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        ret = proc.wait()
    if ret != 0 and not frames:
        raise RuntimeError(f"ffmpeg failed decoding {video_path}: {stderr}")
    return frames, info


def load_mask_frames(
    mask_path: str,
    target_height: int,
    target_width: int,
    num_frames: int,
) -> list[np.ndarray]:
    """Load a mask image (broadcast to all frames) or mask video as ``[0, 1]`` float32 masks."""
    p = Path(mask_path)
    if not p.exists():
        raise FileNotFoundError(f"Mask file not found: {mask_path}")

    img_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
    if p.suffix.lower() in img_exts:
        with Image.open(p) as im:
            gray = im.convert("L").resize((target_width, target_height), Image.BILINEAR)
            arr = (np.array(gray, dtype=np.float32) / 255.0).clip(0.0, 1.0)
        return [arr.copy() for _ in range(num_frames)]

    raw_frames, _ = decode_video_frames_rgb(str(p), max_frames=num_frames)
    if not raw_frames:
        raise ValueError(f"Mask video produced 0 frames: {mask_path}")

    masks: list[np.ndarray] = []
    for f in raw_frames:
        gray_u8 = f.mean(axis=2).astype(np.uint8)
        if gray_u8.shape != (target_height, target_width):
            gray_u8 = np.array(
                Image.fromarray(gray_u8).resize((target_width, target_height), Image.BILINEAR),
                dtype=np.uint8,
            )
        masks.append((gray_u8.astype(np.float32) / 255.0).clip(0.0, 1.0))

    # Pad with last mask if mask video is slightly shorter than source
    while len(masks) < num_frames:
        masks.append(masks[-1].copy())
    return masks[:num_frames]


def encode_frames_with_audio(
    frames_rgb: Sequence[np.ndarray],
    output_path: str,
    *,
    fps: float,
    audio_source_path: str | None = None,
    crf: int = 18,
) -> str:
    """Encode RGB uint8 frames to H.264 mp4, optionally stream-copying original audio."""
    if not frames_rgb:
        raise ValueError("Cannot encode empty frame sequence")

    h, w = frames_rgb[0].shape[:2]
    # Ensure even dimensions for yuv420p
    out_h = h // 2 * 2
    out_w = w // 2 * 2
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = find_ffmpeg()
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "pipe:0",
    ]
    if audio_source_path is not None:
        cmd.extend(["-i", str(audio_source_path), "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy", "-shortest"])

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(crf),
            "-movflags",
            "+faststart",
            str(out_file),
        ]
    )

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in frames_rgb:
            if frame.shape[0] != out_h or frame.shape[1] != out_w:
                frame = np.ascontiguousarray(frame[:out_h, :out_w])
            else:
                frame = np.ascontiguousarray(frame)
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        ret = proc.wait()

    if ret != 0:
        raise RuntimeError(f"ffmpeg failed encoding {output_path}: {stderr}")
    return str(out_file)


class StreamingVideoReader:
    """Constant-memory frame-by-frame RGB video reader backed by an ffmpeg pipe."""

    def __init__(self, video_path: str, *, max_frames: int | None = None) -> None:
        self.video_path = str(video_path)
        self.max_frames = max_frames
        self.info: VideoInfo = probe_video_info(self.video_path)
        self.width = int(self.info.width)
        self.height = int(self.info.height)
        self._frame_bytes = self.width * self.height * 3
        self._proc: subprocess.Popen[bytes] | None = None
        self._frames_read = 0

    def __enter__(self) -> StreamingVideoReader:
        ffmpeg = find_ffmpeg()
        cmd = [ffmpeg, "-v", "error", "-i", self.video_path]
        if self.max_frames is not None:
            cmd.extend(["-vframes", str(self.max_frames)])
        cmd.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return self

    def read_frame(self) -> np.ndarray | None:
        """Read the next ``(H, W, 3)`` uint8 RGB frame, or ``None`` at EOF."""
        assert self._proc is not None and self._proc.stdout is not None
        if self.max_frames is not None and self._frames_read >= self.max_frames:
            return None
        buf = self._proc.stdout.read(self._frame_bytes)
        if len(buf) < self._frame_bytes:
            return None
        self._frames_read += 1
        return np.frombuffer(buf, dtype=np.uint8).reshape(self.height, self.width, 3).copy()

    def read_chunk(self, count: int) -> list[np.ndarray]:
        """Read up to ``count`` frames."""
        frames: list[np.ndarray] = []
        for _ in range(count):
            f = self.read_frame()
            if f is None:
                break
            frames.append(f)
        return frames

    def close(self) -> None:
        if self._proc is None:
            return
        if self._proc.stdout:
            self._proc.stdout.close()
        stderr = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
        if self._proc.stderr:
            self._proc.stderr.close()
        ret = self._proc.wait()
        self._proc = None
        if ret != 0 and self._frames_read == 0:
            raise RuntimeError(f"ffmpeg failed decoding {self.video_path}: {stderr}")

    def __exit__(self, *_exc: object) -> None:
        self.close()


class StreamingMaskReader:
    """Constant-memory mask reader for a static mask image or a mask video."""

    _IMG_EXTS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"})

    def __init__(self, mask_path: str, *, target_height: int, target_width: int) -> None:
        self.mask_path = Path(mask_path)
        if not self.mask_path.exists():
            raise FileNotFoundError(f"Mask file not found: {mask_path}")
        self.target_height = target_height
        self.target_width = target_width
        self._static_mask: np.ndarray | None = None
        self._reader: StreamingVideoReader | None = None
        self._last_mask: np.ndarray | None = None

    def __enter__(self) -> StreamingMaskReader:
        if self.mask_path.suffix.lower() in self._IMG_EXTS:
            with Image.open(self.mask_path) as im:
                gray = im.convert("L").resize((self.target_width, self.target_height), Image.BILINEAR)
                self._static_mask = (np.array(gray, dtype=np.float32) / 255.0).clip(0.0, 1.0)
        else:
            self._reader = StreamingVideoReader(str(self.mask_path))
            self._reader.__enter__()
        return self

    def read_mask(self) -> np.ndarray:
        """Return the next ``(H, W)`` float32 mask in ``[0, 1]``."""
        if self._static_mask is not None:
            return self._static_mask.copy()
        assert self._reader is not None
        frame = self._reader.read_frame()
        if frame is None:
            if self._last_mask is None:
                raise ValueError(f"Mask video produced 0 frames: {self.mask_path}")
            return self._last_mask.copy()
        gray_u8 = frame.mean(axis=2).astype(np.uint8)
        if gray_u8.shape != (self.target_height, self.target_width):
            gray_u8 = np.array(
                Image.fromarray(gray_u8).resize((self.target_width, self.target_height), Image.BILINEAR),
                dtype=np.uint8,
            )
        mask = (gray_u8.astype(np.float32) / 255.0).clip(0.0, 1.0)
        self._last_mask = mask
        return mask

    def close(self) -> None:
        if self._reader is not None:
            self._reader.close()
            self._reader = None

    def __exit__(self, *_exc: object) -> None:
        self.close()


class StreamingVideoWriter:
    """Constant-memory frame-by-frame H.264 writer with optional lossless audio stream copy."""

    def __init__(
        self,
        output_path: str,
        *,
        width: int,
        height: int,
        fps: float,
        audio_source_path: str | None = None,
        crf: int = 18,
    ) -> None:
        self.output_path = Path(output_path)
        self.out_w = width // 2 * 2
        self.out_h = height // 2 * 2
        self.fps = fps
        self.audio_source_path = audio_source_path
        self.crf = crf
        self._proc: subprocess.Popen[bytes] | None = None
        self.frames_written = 0

    def __enter__(self) -> StreamingVideoWriter:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg = find_ffmpeg()
        cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.out_w}x{self.out_h}",
            "-r",
            f"{self.fps:.6f}",
            "-i",
            "pipe:0",
        ]
        if self.audio_source_path is not None:
            cmd.extend(
                ["-i", str(self.audio_source_path), "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy", "-shortest"]
            )
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                str(self.crf),
                "-movflags",
                "+faststart",
                str(self.output_path),
            ]
        )
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        return self

    def write_frame(self, frame: np.ndarray) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        if frame.shape[0] != self.out_h or frame.shape[1] != self.out_w:
            buf = np.ascontiguousarray(frame[: self.out_h, : self.out_w])
        else:
            buf = np.ascontiguousarray(frame)
        self._proc.stdin.write(buf.tobytes())
        self.frames_written += 1

    def close(self) -> None:
        if self._proc is None:
            return
        if self._proc.stdin:
            self._proc.stdin.close()
        stderr = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
        if self._proc.stderr:
            self._proc.stderr.close()
        ret = self._proc.wait()
        self._proc = None
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed encoding {self.output_path}: {stderr}")

    def __exit__(self, *_exc: object) -> None:
        self.close()
