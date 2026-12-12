"""Pure CLI command construction and validation for all ltx-2-mlx subcommands."""

from __future__ import annotations

import shlex
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from ltx_web_mlx.schemas import (
    A2VParams,
    AddMosaicParams,
    DemosaicParams,
    EnhanceParams,
    ExtendParams,
    GenerateParams,
    HDRICLoraParams,
    ICLoraParams,
    ImageAnchor,
    JobRequest,
    LipDubParams,
    PreprocessParams,
    RetakeParams,
    SliceParams,
    TrainParams,
)


class CommandValidationError(ValueError):
    """Raised when job parameters violate CLI or model-version constraints."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


@dataclass
class BuiltCommand:
    argv: list[str]
    display_command: str
    env_overrides: dict[str, str] = field(default_factory=dict)
    output_path: str | None = None
    stepwise_dir: str | None = None
    warnings: list[str] = field(default_factory=list)


def _default_output_path(data_dir: Path, kind: str, ext: str = ".mp4") -> str:
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    short = uuid4().hex[:6]
    out_dir = data_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    return str(out_dir / f"{ts}_{kind}_{short}{ext}")


def _append_image_anchors(args: list[str], images: list[ImageAnchor]) -> None:
    for img in images:
        args.extend(["--image", img.path, str(img.frame_idx), str(img.strength)])
        if img.binding != "auto":
            args.append(img.binding)
        if img.crf is not None:
            args.append(str(img.crf))


def _format_display(sub_args: list[str], env_overrides: dict[str, str]) -> str:
    prefix = [f"{k}={shlex.quote(v)}" for k, v in env_overrides.items()]
    cmd = ["ltx-2-mlx", *[shlex.quote(a) for a in sub_args]]
    return " ".join([*prefix, *cmd])


def _check_frame_grid(frames: int, warnings: list[str]) -> None:
    if (frames - 1) % 8 != 0:
        snapped = ((frames - 1) // 8) * 8 + 1
        warnings.append(f"Frame count {frames} is off the 8k+1 grid; CLI will floor it to {snapped}.")


def _check_dim_grid(height: int, width: int, warnings: list[str], divisor: int = 64) -> None:
    if height % divisor != 0 or width % divisor != 0:
        warnings.append(f"Dimensions {width}x{height} are not multiples of {divisor}; CLI will round down.")


def build_command(
    req: JobRequest,
    data_dir: Path,
    model_version: str | None = None,
    executable: list[str] | None = None,
) -> BuiltCommand:
    """Validate JobRequest and build safe argv + display string."""
    p = req.params
    errors: list[str] = []
    warnings: list[str] = []
    env_overrides: dict[str, str] = {}
    sub_args: list[str] = []
    output_path: str | None = None
    stepwise_dir: str | None = None

    def _add_compute_dtype(val: str) -> None:
        if val == "float16":
            env_overrides["LTX2_COMPUTE_DTYPE"] = "float16"

    if isinstance(p, GenerateParams):
        output_path = p.output or _default_output_path(data_dir, f"gen_{p.mode}")
        sub_args.extend(["generate", f"--{p.mode}", "--model", p.model, "--prompt", p.prompt, "-o", output_path])
        sub_args.extend(["-H", str(p.height), "-W", str(p.width), "--frame-rate", str(p.frame_rate)])

        is_distilled_family = p.mode in ("distilled", "dfr")
        is_cfg_family = p.mode in ("one-stage", "two-stage", "two-stages-hq")

        # Model version guards
        if model_version == "2.3":
            if p.mode == "dfr":
                errors.append("DFR mode (--dfr) requires an LTX-2.5 model pack.")
            if p.video_decoder == "diffusion":
                errors.append("Diffusion video decoder (--video-decoder diffusion) requires an LTX-2.5 model pack.")
            if p.num_generated_keyframes > 0:
                errors.append("--num-generated-keyframes requires an LTX-2.5 model pack.")
            if p.auto_duration or p.frames is None:
                errors.append("Auto duration (omitting --frames) is only supported on LTX-2.5 packs; specify --frames.")
        elif model_version == "2.5":
            if p.enhance_prompt:
                errors.append("--enhance-prompt uses Gemma 3 and is only supported on LTX-2.3 packs.")
            if p.enable_teacache:
                errors.append("--enable-teacache is only supported on LTX-2.3 packs.")

        # Mode mutual-exclusion guards
        if is_distilled_family:
            if p.cfg_scale is not None:
                errors.append(f"--cfg-scale is not supported in --{p.mode} mode.")
            if p.stg_scale is not None:
                errors.append(f"--stg-scale is not supported in --{p.mode} mode.")
            if p.enable_teacache:
                errors.append(f"--enable-teacache is not supported in --{p.mode} mode.")
            if p.negative_prompt and not p.nag:
                errors.append(f"--negative-prompt in --{p.mode} mode requires enabling --nag.")
        if p.nag and not is_distilled_family:
            errors.append("--nag is only supported on --distilled and --dfr modes.")
        if p.nag and not p.negative_prompt:
            errors.append("--nag requires a non-empty --negative-prompt.")
        if p.refine_audio and p.mode != "two-stage":
            errors.append("--refine-audio is only supported on --two-stage mode.")
        if p.mode == "dfr" and (p.temporal_upscalings > 0 or p.spatial_upscalings == 2):
            if p.segments:
                errors.append("Prompt Relay (--segment) cannot be combined with DFR temporal/spatial upscalings.")
            if p.tile_frames is not None or p.tile_spatial is not None:
                errors.append("Modality tiling (--tile-*) cannot be combined with DFR temporal/spatial upscalings.")

        # Frames / Auto duration
        if p.auto_duration:
            if p.auto_duration_range:
                sub_args.extend(["--auto-duration", p.auto_duration_range])
        elif p.frames is not None:
            _check_frame_grid(p.frames, warnings)
            sub_args.extend(["-f", str(p.frames)])

        if p.mode != "one-stage":
            _check_dim_grid(p.height, p.width, warnings, 64)

        if p.seed != -1:
            sub_args.extend(["--seed", str(p.seed)])
        if p.gemma:
            sub_args.extend(["--gemma", p.gemma])

        _append_image_anchors(sub_args, p.images)
        for seg in p.segments:
            seg_val = f"{seg.prompt}:{seg.frames}" if seg.frames else seg.prompt
            sub_args.extend(["--segment", seg_val])

        if p.mode == "one-stage":
            if p.steps is not None:
                sub_args.extend(["--steps", str(p.steps)])
        else:
            if p.stage1_steps is not None:
                sub_args.extend(["--stage1-steps", str(p.stage1_steps)])
            if p.stage2_steps is not None:
                sub_args.extend(["--stage2-steps", str(p.stage2_steps)])

        if is_cfg_family:
            if p.cfg_scale is not None:
                sub_args.extend(["--cfg-scale", str(p.cfg_scale)])
            if p.stg_scale is not None:
                sub_args.extend(["--stg-scale", str(p.stg_scale)])
            if p.negative_prompt is not None:
                sub_args.extend(["--negative-prompt", p.negative_prompt])

        if p.nag and is_distilled_family:
            sub_args.append("--nag")
            if p.negative_prompt is not None:
                sub_args.extend(["--negative-prompt", p.negative_prompt])
            if p.nag_scale is not None:
                sub_args.extend(["--nag-scale", str(p.nag_scale)])
            if p.nag_alpha is not None:
                sub_args.extend(["--nag-alpha", str(p.nag_alpha)])
            if p.nag_tau is not None:
                sub_args.extend(["--nag-tau", str(p.nag_tau)])

        if p.mode == "dfr":
            if p.detailing_lora:
                sub_args.extend(["--detailing-lora", p.detailing_lora])
            if p.spatial_upscalings != 1:
                sub_args.extend(["--spatial-upscalings", str(p.spatial_upscalings)])
            if p.temporal_upscalings != 0:
                sub_args.extend(["--temporal-upscalings", str(p.temporal_upscalings)])
        elif p.num_generated_keyframes > 0:
            sub_args.extend(["--num-generated-keyframes", str(p.num_generated_keyframes)])

        if p.video_decoder != "conv":
            sub_args.extend(["--video-decoder", p.video_decoder])
        if p.refine_audio:
            sub_args.append("--refine-audio")
        if p.no_audio:
            sub_args.append("--no-audio")
        if p.enhance_prompt:
            sub_args.append("--enhance-prompt")

        for lora in p.loras:
            sub_args.extend(["--lora", lora.path, str(lora.strength)])
        if p.dev_transformer:
            sub_args.extend(["--dev-transformer", p.dev_transformer])
        if p.distilled_lora:
            sub_args.extend(["--distilled-lora", p.distilled_lora])
        if p.distilled_lora_strength is not None:
            sub_args.extend(["--distilled-lora-strength", str(p.distilled_lora_strength)])

        if p.low_ram:
            sub_args.append("--low-ram")
        if p.tile_frames is not None:
            sub_args.extend(["--tile-frames", str(p.tile_frames)])
        if p.tile_spatial is not None:
            sub_args.extend(["--tile-spatial", str(p.tile_spatial)])
        if p.tile_overlap is not None:
            sub_args.extend(["--tile-overlap", str(p.tile_overlap)])
        if p.enable_teacache:
            sub_args.append("--enable-teacache")
            if p.teacache_thresh is not None:
                sub_args.extend(["--teacache-thresh", str(p.teacache_thresh)])

        if p.stepwise_preview:
            stepwise_dir = str(data_dir / "previews" / uuid4().hex[:10])
            sub_args.extend(
                [
                    "--stepwise-image-output-dir",
                    stepwise_dir,
                    "--stepwise-interval",
                    str(p.stepwise_interval),
                    "--stepwise-frames",
                    str(p.stepwise_frames),
                ]
            )
        _add_compute_dtype(p.compute_dtype)

    elif isinstance(p, A2VParams):
        output_path = p.output or _default_output_path(data_dir, f"a2v_{p.mode}")
        sub_args.extend(["a2v", "--model", p.model, "--prompt", p.prompt, "--audio", p.audio, "-o", output_path])
        sub_args.extend(
            ["-H", str(p.height), "-W", str(p.width), "-f", str(p.frames), "--frame-rate", str(p.frame_rate)]
        )
        _check_frame_grid(p.frames, warnings)
        _check_dim_grid(p.height, p.width, warnings, 64)

        if p.mode == "distilled":
            sub_args.append("--distilled")
        elif p.mode == "dfr":
            if model_version == "2.3":
                errors.append("a2v --dfr requires an LTX-2.5 model pack.")
            sub_args.append("--dfr")
            if p.detailing_lora:
                sub_args.extend(["--detailing-lora", p.detailing_lora])

        if p.mode in ("distilled", "dfr"):
            if p.cfg_scale is not None or p.stg_scale is not None or p.negative_prompt or p.enable_teacache:
                errors.append(f"a2v --{p.mode} does not accept CFG/STG/negative-prompt/TeaCache options.")
        else:
            if p.cfg_scale is not None:
                sub_args.extend(["--cfg-scale", str(p.cfg_scale)])
            if p.stg_scale is not None:
                sub_args.extend(["--stg-scale", str(p.stg_scale)])
            if p.negative_prompt is not None:
                sub_args.extend(["--negative-prompt", p.negative_prompt])
            if p.enable_teacache:
                if model_version == "2.5":
                    errors.append("--enable-teacache is only supported on LTX-2.3 packs.")
                sub_args.append("--enable-teacache")
                if p.teacache_thresh is not None:
                    sub_args.extend(["--teacache-thresh", str(p.teacache_thresh)])

        if p.audio_start > 0:
            sub_args.extend(["--audio-start", str(p.audio_start)])
        if p.stage1_steps is not None:
            sub_args.extend(["--stage1-steps", str(p.stage1_steps)])
        if p.stage2_steps is not None:
            sub_args.extend(["--stage2-steps", str(p.stage2_steps)])
        _append_image_anchors(sub_args, p.images)
        if p.seed != -1:
            sub_args.extend(["--seed", str(p.seed)])
        if p.low_ram:
            sub_args.append("--low-ram")
        if p.stepwise_preview:
            stepwise_dir = str(data_dir / "previews" / uuid4().hex[:10])
            sub_args.extend(["--stepwise-image-output-dir", stepwise_dir, "--stepwise-interval", str(p.stepwise_interval)])
        _add_compute_dtype(p.compute_dtype)

    elif isinstance(p, RetakeParams):
        if p.end <= p.start:
            errors.append("Retake --end must be strictly greater than --start.")
        output_path = p.output or _default_output_path(data_dir, "retake")
        sub_args.extend(
            [
                "retake",
                "--model",
                p.model,
                "--prompt",
                p.prompt,
                "--video",
                p.video,
                "--start",
                str(p.start),
                "--end",
                str(p.end),
                "-o",
                output_path,
            ]
        )
        if p.distilled:
            sub_args.append("--distilled")
            if p.cfg_scale is not None or p.stg_scale is not None or p.negative_prompt:
                errors.append("retake --distilled does not accept --cfg-scale, --stg-scale, or --negative-prompt.")
        else:
            if p.cfg_scale is not None:
                sub_args.extend(["--cfg-scale", str(p.cfg_scale)])
            if p.stg_scale is not None:
                sub_args.extend(["--stg-scale", str(p.stg_scale)])
            if p.negative_prompt is not None:
                sub_args.extend(["--negative-prompt", p.negative_prompt])
        if p.steps is not None:
            sub_args.extend(["--steps", str(p.steps)])
        if p.no_regen_audio:
            sub_args.append("--no-regen-audio")
        if p.seed != -1:
            sub_args.extend(["--seed", str(p.seed)])
        if p.low_ram:
            sub_args.append("--low-ram")
        if p.stepwise_preview:
            stepwise_dir = str(data_dir / "previews" / uuid4().hex[:10])
            sub_args.extend(["--stepwise-image-output-dir", stepwise_dir])
        _add_compute_dtype(p.compute_dtype)

    elif isinstance(p, ExtendParams):
        output_path = p.output or _default_output_path(data_dir, "extend")
        sub_args.extend(
            [
                "extend",
                "--model",
                p.model,
                "--prompt",
                p.prompt,
                "--video",
                p.video,
                "--extend-frames",
                str(p.extend_frames),
                "-o",
                output_path,
            ]
        )
        if p.distilled:
            sub_args.append("--distilled")
            if p.direction != "after":
                errors.append("extend --distilled only supports --direction after.")
            if p.steps is not None or p.cfg_scale is not None or p.stg_scale is not None or p.negative_prompt:
                errors.append("extend --distilled does not accept --steps, --cfg-scale, --stg-scale, or --negative-prompt.")
            _append_image_anchors(sub_args, p.images)
        else:
            if p.direction != "after":
                sub_args.extend(["--direction", p.direction])
            if p.steps is not None:
                sub_args.extend(["--steps", str(p.steps)])
            if p.cfg_scale is not None:
                sub_args.extend(["--cfg-scale", str(p.cfg_scale)])
            if p.stg_scale is not None:
                sub_args.extend(["--stg-scale", str(p.stg_scale)])
            if p.negative_prompt is not None:
                sub_args.extend(["--negative-prompt", p.negative_prompt])
        if p.seed != -1:
            sub_args.extend(["--seed", str(p.seed)])
        if p.low_ram:
            sub_args.append("--low-ram")
        if p.stepwise_preview:
            stepwise_dir = str(data_dir / "previews" / uuid4().hex[:10])
            sub_args.extend(["--stepwise-image-output-dir", stepwise_dir])
        _add_compute_dtype(p.compute_dtype)

    elif isinstance(p, LipDubParams):
        if model_version == "2.5":
            errors.append("lipdub currently requires an LTX-2.3 pack (2.5 Dub-It LoRA not yet available).")
        output_path = p.output or _default_output_path(data_dir, "lipdub")
        sub_args.extend(
            [
                "lipdub",
                "--model",
                p.model,
                "--prompt",
                p.prompt,
                "--reference-video",
                p.reference_video,
                "--lora",
                p.lora_path,
                str(p.lora_strength),
                "-o",
                output_path,
            ]
        )
        if p.reference_strength != 1.0:
            sub_args.extend(["--reference-strength", str(p.reference_strength)])
        if p.stage1_steps is not None:
            sub_args.extend(["--stage1-steps", str(p.stage1_steps)])
        if p.stage2_steps is not None:
            sub_args.extend(["--stage2-steps", str(p.stage2_steps)])
        if p.seed != -1:
            sub_args.extend(["--seed", str(p.seed)])
        if p.low_ram:
            sub_args.append("--low-ram")
        _add_compute_dtype(p.compute_dtype)

    elif isinstance(p, ICLoraParams):
        output_path = p.output or _default_output_path(data_dir, "ic_lora")
        sub_args.extend(
            [
                "ic-lora",
                "--model",
                p.model,
                "--prompt",
                p.prompt,
                "--lora",
                p.lora_path,
                str(p.lora_strength),
                "--video-conditioning",
                p.video_conditioning,
                str(p.conditioning_strength),
                "-H",
                str(p.height),
                "-W",
                str(p.width),
                "-f",
                str(p.frames),
                "--frame-rate",
                str(p.frame_rate),
                "-o",
                output_path,
            ]
        )
        _check_frame_grid(p.frames, warnings)
        if p.topology == "stage-2-ic-lora":
            sub_args.append("--stage-2-ic-lora")
        elif p.topology == "single-stage":
            sub_args.append("--single-stage")
        elif p.topology == "upsample-only":
            sub_args.append("--upsample-only")
        elif p.topology == "skip-stage-2":
            sub_args.append("--skip-stage-2")

        if p.sampler == "euler_ancestral_cfg_pp":
            if p.topology != "single-stage":
                errors.append("--sampler euler_ancestral_cfg_pp requires --single-stage topology.")
            sub_args.extend(["--sampler", p.sampler])
            if p.negative_prompt is not None:
                sub_args.extend(["--negative-prompt", p.negative_prompt])
        elif p.negative_prompt:
            errors.append("--negative-prompt on ic-lora is only supported with euler_ancestral_cfg_pp sampler.")

        if p.loop_still_references:
            sub_args.append("--loop-still-references")
        _append_image_anchors(sub_args, p.images)
        if p.stage1_steps is not None:
            sub_args.extend(["--stage1-steps", str(p.stage1_steps)])
        if p.stage2_steps is not None:
            sub_args.extend(["--stage2-steps", str(p.stage2_steps)])
        if p.dev_transformer:
            sub_args.extend(["--dev-transformer", p.dev_transformer])
        if p.distilled_lora:
            sub_args.extend(["--distilled-lora", p.distilled_lora])
        if p.distilled_lora_strength is not None:
            sub_args.extend(["--distilled-lora-strength", str(p.distilled_lora_strength)])
        if p.seed != -1:
            sub_args.extend(["--seed", str(p.seed)])
        if p.low_ram:
            sub_args.append("--low-ram")
        if p.stepwise_preview:
            stepwise_dir = str(data_dir / "previews" / uuid4().hex[:10])
            sub_args.extend(["--stepwise-image-output-dir", stepwise_dir])
        _add_compute_dtype(p.compute_dtype)

    elif isinstance(p, HDRICLoraParams):
        if model_version == "2.3":
            errors.append("hdr-ic-lora requires an LTX-2.5 model pack.")
        output_path = p.output or _default_output_path(data_dir, "hdr")
        sub_args.extend(
            [
                "hdr-ic-lora",
                "--model",
                p.model,
                "--input",
                p.input,
                "--hdr-lora",
                p.hdr_lora,
                "--text-embeddings",
                p.text_embeddings,
                "-o",
                output_path,
                "--input-colorspace",
                p.input_colorspace,
                "--exr-colorspace",
                p.exr_colorspace,
            ]
        )
        if p.frame_rate is not None:
            sub_args.extend(["--frame-rate", str(p.frame_rate)])
        if p.high_quality:
            sub_args.append("--high-quality")
        if p.no_keyframes:
            sub_args.append("--no-keyframes")
        elif p.keyframe_strength != 0.95:
            sub_args.extend(["--keyframe-strength", str(p.keyframe_strength)])
        if p.seed != -1:
            sub_args.extend(["--seed", str(p.seed)])
        if p.low_ram:
            sub_args.append("--low-ram")

    elif isinstance(p, DemosaicParams):
        output_path = p.output or _default_output_path(data_dir, "demosaic")
        sub_args.extend(
            [
                "demosaic",
                "--model",
                p.model,
                "--input",
                p.input,
                "--lora",
                p.lora,
                "-o",
                output_path,
                "--detector",
                p.detector,
                "--crf",
                str(p.crf),
            ]
        )
        if p.detector_onnx:
            sub_args.extend(["--detector-onnx", p.detector_onnx])
        if p.mask:
            sub_args.extend(["--mask", p.mask])
        if p.bbox:
            sub_args.extend(["--bbox", p.bbox])
        if p.prompt:
            sub_args.extend(["--prompt", p.prompt])
        if p.prompt_embeddings:
            sub_args.extend(["--prompt-embeddings", p.prompt_embeddings])
        if p.two_stage:
            sub_args.append("--two-stage")
        if p.window_frames is not None:
            sub_args.extend(["--window-frames", str(p.window_frames)])
        if p.overlap_frames is not None:
            sub_args.extend(["--overlap-frames", str(p.overlap_frames)])
        if p.roi_size is not None:
            sub_args.extend(["--roi-size", str(p.roi_size)])
        if p.no_audio:
            sub_args.append("--no-audio")
        if p.max_frames is not None:
            sub_args.extend(["--max-frames", str(p.max_frames)])
        if p.seed != -1:
            sub_args.extend(["--seed", str(p.seed)])
        if p.low_ram:
            sub_args.append("--low-ram")

    elif isinstance(p, AddMosaicParams):
        output_path = p.output or _default_output_path(data_dir, "mosaic")
        sub_args.extend(["add-mosaic", "--input", p.input, "-o", output_path, "--crf", str(p.crf)])
        if p.random_mosaic and not p.bbox:
            sub_args.append("--random-mosaic")
        if p.bbox:
            sub_args.extend(["--bbox", p.bbox])
        if p.block_size is not None:
            sub_args.extend(["--block-size", str(p.block_size)])
        if p.block_size_range:
            sub_args.extend(["--block-size-range", p.block_size_range])
        if p.blur_sigma is not None:
            sub_args.extend(["--blur-sigma", str(p.blur_sigma)])
        if p.mask_output:
            sub_args.extend(["--mask-output", p.mask_output])
        if p.no_audio:
            sub_args.append("--no-audio")
        if p.max_frames is not None:
            sub_args.extend(["--max-frames", str(p.max_frames)])
        if p.seed != -1:
            sub_args.extend(["--seed", str(p.seed)])

    elif isinstance(p, SliceParams):
        output_path = p.output
        sub_args.extend(
            [
                "slice",
                *p.sources,
                "-o",
                p.output,
                "--interval",
                str(p.interval),
                "--res",
                p.res,
                "--fps",
                str(p.fps),
                "--fit",
                p.fit,
                "--min-length",
                str(p.min_length),
                "--sample",
                p.sample,
                "--crf",
                str(p.crf),
            ]
        )
        if p.max_clips is not None:
            sub_args.extend(["--max-clips", str(p.max_clips)])
        if p.skip_start > 0:
            sub_args.extend(["--skip-start", str(p.skip_start)])
        if p.skip_end > 0:
            sub_args.extend(["--skip-end", str(p.skip_end)])
        if p.caption_template:
            sub_args.extend(["--caption-template", p.caption_template])

    elif isinstance(p, PreprocessParams):
        output_path = p.output
        sub_args.extend(
            [
                "preprocess",
                "--videos",
                p.videos,
                "-o",
                p.output,
                "--model",
                p.model,
                "--max-frames",
                str(p.max_frames),
                "--caption-ext",
                p.caption_ext,
            ]
        )
        if p.captions:
            sub_args.extend(["--captions", p.captions])
        if p.height is not None:
            sub_args.extend(["-H", str(p.height)])
        if p.width is not None:
            sub_args.extend(["-W", str(p.width)])
        if p.frame_rate is not None:
            sub_args.extend(["--frame-rate", str(p.frame_rate)])
        if p.with_audio:
            sub_args.append("--with-audio")
        if p.reference_videos:
            sub_args.extend(["--reference-videos", p.reference_videos])
        if p.reference_height is not None:
            sub_args.extend(["--reference-height", str(p.reference_height)])
        if p.reference_width is not None:
            sub_args.extend(["--reference-width", str(p.reference_width)])

    elif isinstance(p, TrainParams):
        sub_args.extend(["train", "--config", p.config])
        if p.low_ram:
            sub_args.append("--low-ram")

    elif isinstance(p, EnhanceParams):
        if model_version == "2.5":
            errors.append("enhance uses Gemma 3 and is only supported on LTX-2.3 packs.")
        sub_args.extend(["enhance", "--prompt", p.prompt, "--mode", p.mode, "--seed", str(p.seed)])
        if p.gemma:
            sub_args.extend(["--gemma", p.gemma])

    if errors:
        raise CommandValidationError(errors)

    exe = executable if executable is not None else [sys.executable, "-m", "ltx_pipelines_mlx.cli"]
    argv = [*exe, *sub_args]
    display_command = _format_display(sub_args, env_overrides)

    return BuiltCommand(
        argv=argv,
        display_command=display_command,
        env_overrides=env_overrides,
        output_path=output_path,
        stepwise_dir=stepwise_dir,
        warnings=warnings,
    )
