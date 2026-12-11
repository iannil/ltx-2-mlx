"""Video Demosaic Pipeline — streaming ROI mosaic removal on top of LTX-2.5 / LTX-2.3 IC-LoRA.

Architecture (constant-RAM streaming, following the Kukkiri / ROI-V2V IC-LoRA paradigm):
1. Stream source frames in rolling temporal windows (``window_frames`` with
   ``overlap_frames`` carry-over) via ``StreamingVideoReader`` — memory stays
   O(window_frames) regardless of total video duration.
2. Obtain per-frame mosaic masks per window via:
   - External mask video / image (``mask_path``, streamed via ``StreamingMaskReader``)
   - Fixed bounding box (``bbox``)
   - Optional ONNX detector (``detector_onnx``)
   - Built-in grid-mosaic detector (``detector="grid"`` / ``"auto"``)
3. Smooth and interpolate mosaic bounding boxes temporally within each window.
4. Encode the text prompt ONCE with Gemma and immediately free Gemma, reusing
   the cached prompt embeddings across all temporal windows.
5. For each window containing mosaic:
   - Crop a stable ROI around the union of mosaic boxes with context padding.
   - Run ``ICLoraPipeline`` (video-only, skipping audio decode) on the ROI clip
     with the demosaic IC-LoRA (e.g. ``kiyo-ltx-v1`` or custom V2V LoRA).
   - Feather-blend restored pixels back onto the window's frames strictly inside
     the mosaic mask (leaving all non-mosaic pixels bit-exact untouched).
6. Linearly cross-fade overlapping tail frames with the next window, flush
   finalized frames immediately to ``StreamingVideoWriter`` (with lossless
   ``ffmpeg -c:a copy`` source audio), and release them from memory.
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

from ltx_core_mlx.utils.memory import aggressive_cleanup
from ltx_pipelines_mlx.demosaic_utils import (
    OnnxMosaicDetector,
    StreamingMaskReader,
    StreamingVideoReader,
    StreamingVideoWriter,
    bbox_from_mask,
    composite_roi_into_frame,
    compute_roi_model_dims,
    compute_window_roi,
    decode_video_frames_rgb,
    detect_mosaic_mask_grid,
    encode_frames_with_audio,
    mask_from_bbox,
    parse_bbox,
    track_and_smooth_boxes,
)
from ltx_pipelines_mlx.ic_lora import ICLoraPipeline
from ltx_pipelines_mlx.utils.blocks import snap_num_frames

logger = logging.getLogger(__name__)

DEFAULT_DEMOSAIC_PROMPT = "clean high quality natural video, sharp realistic details, consistent lighting and texture"

# Callable signature for custom / test ROI restoration backends:
# (roi_frames_rgb, model_height, model_width, fps, seed) -> restored_frames_rgb
RoiRestorerFn = Callable[[list[np.ndarray], int, int, float, int], list[np.ndarray]]


@dataclass
class DemosaicResult:
    """Summary returned by :meth:`DemosaicPipeline.restore`."""

    output_path: str
    total_frames: int
    detected_frames: int
    windows_processed: int
    fps: float
    preserved_audio: bool


class DemosaicPipeline:
    """Constant-RAM streaming ROI video mosaic removal pipeline powered by LTX-2 IC-LoRA.

    Args:
        model_dir: Path to LTX-2.5 or LTX-2.3 MLX model pack (or HuggingFace repo ID).
        lora_paths: List of ``(lora_path, strength)`` tuples for demosaic IC-LoRA weights.
        gemma_model_id: Gemma text encoder model ID (for 2.3 packs; 2.5 packs use bundled Gemma).
        low_memory: Aggressive memory cleanup between phases.
        low_ram_streaming: Enable ``--low-ram`` block streaming for 16-32 GB Macs.
        dev_transformer: Optional dev transformer filename for dev-mode IC-LoRA.
        distilled_lora: Optional distilled LoRA filename for dev-mode IC-LoRA.
        distilled_lora_strength: Strength of distilled LoRA in dev mode.
        roi_restorer: Optional injectable ROI restoration callable (primarily for
            testing or custom non-IC-LoRA backends). When ``None``, uses
            :class:`ICLoraPipeline`.
    """

    def __init__(
        self,
        model_dir: str,
        lora_paths: list[tuple[str, float]] | None = None,
        *,
        gemma_model_id: str = "mlx-community/gemma-3-12b-it-4bit",
        low_memory: bool = True,
        low_ram_streaming: bool = False,
        dev_transformer: str | None = None,
        distilled_lora: str | None = None,
        distilled_lora_strength: float = 0.5,
        roi_restorer: RoiRestorerFn | None = None,
    ) -> None:
        self.model_dir = model_dir
        self.lora_paths = list(lora_paths or [])
        self.gemma_model_id = gemma_model_id
        self.low_memory = low_memory
        self.low_ram_streaming = low_ram_streaming
        self.dev_transformer = dev_transformer
        self.distilled_lora = distilled_lora
        self.distilled_lora_strength = distilled_lora_strength
        self._roi_restorer = roi_restorer
        self._ic_lora: ICLoraPipeline | None = None
        self._cached_prompt: str | None = None
        self._cached_text_embeds: tuple[mx.array, mx.array] | None = None

    def _get_ic_lora(self) -> ICLoraPipeline:
        if self._ic_lora is None:
            pipe = ICLoraPipeline(
                model_dir=self.model_dir,
                lora_paths=self.lora_paths,
                gemma_model_id=self.gemma_model_id,
                low_memory=self.low_memory,
                low_ram_streaming=self.low_ram_streaming,
                dev_transformer=self.dev_transformer,
                distilled_lora=self.distilled_lora,
                distilled_lora_strength=self.distilled_lora_strength,
            )
            # Demosaic preserves original audio via ffmpeg stream copy; never waste
            # compute/RAM decoding synthetic audio from the diffusion model.
            pipe.generate_audio = False
            self._ic_lora = pipe
        return self._ic_lora

    def _load_prompt_embeddings_file(self, path: str) -> tuple[mx.array, mx.array]:
        """Load precomputed prompt embeddings (e.g. ``kiyo-ltx-v1-prompt.safetensors``)."""
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Prompt embeddings file not found: {path}")
        weights = mx.load(str(file_path))
        assert isinstance(weights, dict)

        video_embeds = weights.get("video_encoding")
        if video_embeds is None:
            video_embeds = weights.get("video_prompt_embeds")
        if video_embeds is None:
            # Fall back to the first tensor if using a single-tensor file
            if len(weights) == 1:
                video_embeds = next(iter(weights.values()))
            else:
                raise KeyError(
                    f"Expected 'video_encoding' or 'video_prompt_embeds' in {path}, got keys {list(weights.keys())}"
                )
        if video_embeds.ndim == 2:
            video_embeds = video_embeds[None, ...]

        audio_embeds = weights.get("audio_encoding")
        if audio_embeds is None:
            audio_embeds = weights.get("audio_prompt_embeds")
        if audio_embeds is None:
            # Demosaic is video-only (source audio is stream-copied); supply zero audio context
            # matching LTX-2.5 audio_cross_attention_dim (2048).
            audio_embeds = mx.zeros((video_embeds.shape[0], video_embeds.shape[1], 2048), dtype=video_embeds.dtype)
        elif audio_embeds.ndim == 2:
            audio_embeds = audio_embeds[None, ...]

        mx.eval(video_embeds, audio_embeds)
        return video_embeds, audio_embeds

    def _get_or_encode_prompt(
        self, prompt: str, *, prompt_embeddings_path: str | None = None
    ) -> tuple[mx.array, mx.array]:
        """Load precomputed embeddings or encode ``prompt`` once with Gemma and free Gemma."""
        cache_key = f"file:{prompt_embeddings_path}" if prompt_embeddings_path else f"text:{prompt}"
        if self._cached_text_embeds is not None and self._cached_prompt == cache_key:
            return self._cached_text_embeds

        if prompt_embeddings_path is not None:
            logger.info("Loading precomputed prompt embeddings (skipping Gemma): %s", prompt_embeddings_path)
            embeds = self._load_prompt_embeddings_file(prompt_embeddings_path)
        else:
            pipe = self._get_ic_lora()
            pipe._load_text_encoder()
            video_embeds, audio_embeds = pipe._encode_text(prompt)
            # NOTE: mx.eval is MLX graph evaluation, NOT Python eval()
            mx.eval(video_embeds, audio_embeds)
            if self.low_memory:
                pipe.prompt_encoder.free()
                aggressive_cleanup()
            embeds = (video_embeds, audio_embeds)

        self._cached_prompt = cache_key
        self._cached_text_embeds = embeds
        return embeds

    def _detect_masks_for_frames(
        self,
        frames: list[np.ndarray],
        *,
        mask_reader: StreamingMaskReader | None,
        fixed_mask: np.ndarray | None,
        detector: str,
        onnx_detector: OnnxMosaicDetector | None,
        min_block_size: int,
        max_block_size: int,
    ) -> list[np.ndarray]:
        if mask_reader is not None:
            return [mask_reader.read_mask() for _ in frames]
        if fixed_mask is not None:
            return [fixed_mask.copy() for _ in frames]

        mode = detector.lower()
        if onnx_detector is not None:
            return onnx_detector.detect(frames)

        if mode in {"auto", "grid"}:
            return [
                detect_mosaic_mask_grid(
                    f,
                    min_block_size=min_block_size,
                    max_block_size=max_block_size,
                )
                for f in frames
            ]

        raise ValueError(f"Unsupported detector mode: {detector!r} (expected 'auto', 'grid', or 'onnx')")

    def _release_ic_lora_models(self) -> None:
        """Free heavy DiT/upsampler/encoder weights held across temporal windows."""
        pipe = self._ic_lora
        if pipe is None:
            return
        pipe.dit = None
        pipe._loras_fused = False
        pipe.prompt_encoder.free()
        pipe.upsampler = None
        pipe.image_conditioner.free()
        pipe._loaded = False
        aggressive_cleanup()

    def _restore_roi_chunk_with_ic_lora(
        self,
        roi_frames: list[np.ndarray],
        model_height: int,
        model_width: int,
        fps: float,
        *,
        prompt: str,
        prompt_embeddings_path: str | None,
        seed: int,
        single_stage: bool,
        stage1_steps: int,
        stage2_steps: int,
        conditioning_strength: float,
        conditioning_attention_strength: float,
    ) -> list[np.ndarray]:
        """Run ICLoraPipeline on one cropped ROI clip using cached text embeddings."""
        orig_len = len(roi_frames)
        # LTX-2 requires num_frames == 8k + 1 (>= 9)
        snapped_len = snap_num_frames(max(9, orig_len))
        if snapped_len < orig_len:
            snapped_len = snap_num_frames(orig_len + 8)

        padded = list(roi_frames)
        while len(padded) < snapped_len:
            padded.append(roi_frames[-1])

        resized = [
            np.array(Image.fromarray(f).resize((model_width, model_height), Image.BICUBIC), dtype=np.uint8)
            for f in padded
        ]

        text_embeds = self._get_or_encode_prompt(prompt, prompt_embeddings_path=prompt_embeddings_path)
        pipe = self._get_ic_lora()

        with tempfile.TemporaryDirectory(prefix="ltx_demosaic_") as tmpdir:
            ref_path = str(Path(tmpdir) / "roi_ref.mp4")
            out_path = str(Path(tmpdir) / "roi_out.mp4")
            encode_frames_with_audio(resized, ref_path, fps=fps, audio_source_path=None, crf=12)

            pipe.generate_and_save(
                prompt=prompt,
                output_path=out_path,
                video_conditioning=[(ref_path, conditioning_strength)],
                height=model_height,
                width=model_width,
                num_frames=snapped_len,
                frame_rate=fps,
                seed=seed,
                stage1_steps=stage1_steps,
                stage2_steps=stage2_steps,
                conditioning_attention_strength=conditioning_attention_strength,
                single_stage=single_stage,
                precomputed_text_embeds=text_embeds,
                keep_models_loaded=True,
            )
            restored, _ = decode_video_frames_rgb(out_path, max_frames=orig_len)

        while len(restored) < orig_len:
            restored.append(restored[-1] if restored else roi_frames[len(restored)])
        return restored[:orig_len]

    def restore(
        self,
        input_path: str,
        output_path: str,
        *,
        mask_path: str | None = None,
        bbox: str | None = None,
        detector: str = "auto",
        detector_onnx: str | None = None,
        min_block_size: int = 6,
        max_block_size: int = 48,
        roi_size: int = 512,
        context_scale: float = 2.0,
        mask_dilate: int = 8,
        feather: int = 12,
        window_frames: int = 33,
        overlap_frames: int = 8,
        prompt: str = DEFAULT_DEMOSAIC_PROMPT,
        prompt_embeddings_path: str | None = None,
        seed: int = 42,
        single_stage: bool = True,
        stage1_steps: int = 8,
        stage2_steps: int = 3,
        conditioning_strength: float = 1.0,
        conditioning_attention_strength: float = 1.0,
        crf: int = 18,
        preserve_audio: bool = True,
        max_frames: int | None = None,
    ) -> DemosaicResult:
        """Stream-restore mosaics from ``input_path`` into ``output_path`` in constant RAM.

        Only ``window_frames`` frames reside in memory at any time. Finalized
        frames are flushed straight to ``ffmpeg`` while non-mosaic pixels stay
        bit-exact copies of the source and original audio is stream-copied.
        """
        in_file = Path(input_path)
        if not in_file.exists():
            raise FileNotFoundError(f"Input video not found: {input_path}")

        snapped_window = snap_num_frames(max(9, window_frames))
        overlap = max(0, min(overlap_frames, snapped_window - 1))
        stride = max(1, snapped_window - overlap)
        roi_multiple = 32 if single_stage else 64

        try:
            with ExitStack() as stack:
                reader = stack.enter_context(StreamingVideoReader(str(in_file), max_frames=max_frames))
                fps = float(reader.info.fps or 24.0)
                has_audio = bool(reader.info.has_audio)
                frame_w, frame_h = reader.width, reader.height

                mask_reader: StreamingMaskReader | None = None
                fixed_mask: np.ndarray | None = None
                onnx_detector: OnnxMosaicDetector | None = None
                if mask_path is not None:
                    mask_reader = stack.enter_context(
                        StreamingMaskReader(mask_path, target_height=frame_h, target_width=frame_w)
                    )
                elif bbox is not None:
                    parsed = parse_bbox(bbox, frame_width=frame_w, frame_height=frame_h)
                    fixed_mask = mask_from_bbox(parsed, frame_height=frame_h, frame_width=frame_w)
                else:
                    mode = detector.lower()
                    if mode == "onnx" or (mode == "auto" and detector_onnx is not None):
                        if detector_onnx is None:
                            raise ValueError("--detector onnx requires --detector-onnx PATH")
                        onnx_detector = stack.enter_context(OnnxMosaicDetector(detector_onnx))

                writer = stack.enter_context(
                    StreamingVideoWriter(
                        output_path,
                        width=frame_w,
                        height=frame_h,
                        fps=fps,
                        audio_source_path=str(in_file) if (preserve_audio and has_audio) else None,
                        crf=crf,
                    )
                )

                # Prime first window
                win_frames = reader.read_chunk(snapped_window)
                if not win_frames:
                    raise ValueError(f"Input video produced 0 frames: {input_path}")

                win_masks = self._detect_masks_for_frames(
                    win_frames,
                    mask_reader=mask_reader,
                    fixed_mask=fixed_mask,
                    detector=detector,
                    onnx_detector=onnx_detector,
                    min_block_size=min_block_size,
                    max_block_size=max_block_size,
                )

                # Carry-over composited frames from previous window's overlap tail
                prev_tail_comp: list[np.ndarray] = []
                total_frames = 0
                detected_frames = 0
                windows_processed = 0
                win_idx = 0

                while win_frames:
                    win_len = len(win_frames)
                    # Peek ahead to determine whether another window follows
                    next_new_frames = reader.read_chunk(stride) if win_len == snapped_window else []
                    has_next = len(next_new_frames) > 0

                    # Smooth bounding boxes for this window
                    raw_boxes = [bbox_from_mask(m, threshold=0.5) for m in win_masks]
                    smoothed_boxes = track_and_smooth_boxes(raw_boxes, frame_width=frame_w, frame_height=frame_h)
                    for idx, (raw_b, sm_b) in enumerate(zip(raw_boxes, smoothed_boxes)):
                        if raw_b is None and sm_b is not None:
                            win_masks[idx] = mask_from_bbox(sm_b, frame_height=frame_h, frame_width=frame_w)

                    # Count newly observed frames (excluding overlap already counted in prior window)
                    carry_len = len(prev_tail_comp)
                    new_start = carry_len
                    total_frames += win_len - new_start
                    detected_frames += sum(1 for b in smoothed_boxes[new_start:] if b is not None)

                    roi = compute_window_roi(
                        smoothed_boxes,
                        frame_width=frame_w,
                        frame_height=frame_h,
                        context_scale=context_scale,
                    )

                    if roi is not None:
                        model_h, model_w = compute_roi_model_dims(roi, target_long_side=roi_size, multiple=roi_multiple)
                        roi_frames = [f[roi.y1 : roi.y2, roi.x1 : roi.x2].copy() for f in win_frames]
                        logger.info(
                            "Window %d (%d frames): ROI=(%d,%d,%d,%d) -> model=%dx%d",
                            win_idx + 1,
                            win_len,
                            roi.x1,
                            roi.y1,
                            roi.x2,
                            roi.y2,
                            model_w,
                            model_h,
                        )
                        if self._roi_restorer is not None:
                            restored_roi = self._roi_restorer(roi_frames, model_h, model_w, fps, seed + win_idx)
                        else:
                            restored_roi = self._restore_roi_chunk_with_ic_lora(
                                roi_frames,
                                model_h,
                                model_w,
                                fps,
                                prompt=prompt,
                                prompt_embeddings_path=prompt_embeddings_path,
                                seed=seed + win_idx,
                                single_stage=single_stage,
                                stage1_steps=stage1_steps,
                                stage2_steps=stage2_steps,
                                conditioning_strength=conditioning_strength,
                                conditioning_attention_strength=conditioning_attention_strength,
                            )
                        win_comp = [
                            composite_roi_into_frame(
                                win_frames[i],
                                restored_roi[i],
                                roi,
                                win_masks[i],
                                dilate_px=mask_dilate,
                                feather_px=feather,
                            )
                            for i in range(win_len)
                        ]
                        windows_processed += 1
                    else:
                        win_comp = list(win_frames)

                    # Linearly cross-fade leading overlap with previous window's composited tail
                    if carry_len > 0:
                        alphas = np.linspace(
                            1.0 / (carry_len + 1), carry_len / (carry_len + 1), carry_len, dtype=np.float32
                        )
                        for i in range(carry_len):
                            a = float(alphas[i])
                            blended = (
                                prev_tail_comp[i].astype(np.float32) * (1.0 - a) + win_comp[i].astype(np.float32) * a
                            )
                            win_comp[i] = np.clip(np.round(blended), 0, 255).astype(np.uint8)

                    if has_next and overlap > 0:
                        # Flush finalized frames [0 .. win_len - overlap) and carry overlap tail forward
                        flush_end = win_len - overlap
                        for i in range(flush_end):
                            writer.write_frame(win_comp[i])

                        prev_tail_comp = win_comp[flush_end:]
                        next_new_masks = self._detect_masks_for_frames(
                            next_new_frames,
                            mask_reader=mask_reader,
                            fixed_mask=fixed_mask,
                            detector=detector,
                            onnx_detector=onnx_detector,
                            min_block_size=min_block_size,
                            max_block_size=max_block_size,
                        )
                        win_frames = win_frames[flush_end:] + next_new_frames
                        win_masks = win_masks[flush_end:] + next_new_masks
                    else:
                        # Final window (or overlap == 0): flush all remaining frames
                        for frame in win_comp:
                            writer.write_frame(frame)
                        prev_tail_comp = []
                        if has_next:
                            next_new_masks = self._detect_masks_for_frames(
                                next_new_frames,
                                mask_reader=mask_reader,
                                fixed_mask=fixed_mask,
                                detector=detector,
                                onnx_detector=onnx_detector,
                                min_block_size=min_block_size,
                                max_block_size=max_block_size,
                            )
                            win_frames = next_new_frames
                            win_masks = next_new_masks
                        else:
                            win_frames = []
                            win_masks = []

                    win_idx += 1
        finally:
            if self.low_memory:
                self._release_ic_lora_models()

        return DemosaicResult(
            output_path=str(output_path),
            total_frames=total_frames,
            detected_frames=detected_frames,
            windows_processed=windows_processed,
            fps=fps,
            preserved_audio=preserve_audio and has_audio,
        )
