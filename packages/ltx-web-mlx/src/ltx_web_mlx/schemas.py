"""Pydantic v2 schemas for LTX-2 MLX Web Studio."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field


class JobKind(StrEnum):
    GENERATE = "generate"
    A2V = "a2v"
    RETAKE = "retake"
    EXTEND = "extend"
    LIPDUB = "lipdub"
    IC_LORA = "ic_lora"
    HDR_IC_LORA = "hdr_ic_lora"
    DEMOSAIC = "demosaic"
    ADD_MOSAIC = "add_mosaic"
    SLICE = "slice"
    PREPROCESS = "preprocess"
    TRAIN = "train"
    ENHANCE = "enhance"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


class ImageAnchor(BaseModel):
    path: str = Field(..., min_length=1)
    frame_idx: str = "0"  # "0", "last", or integer string
    strength: float = Field(default=1.0, ge=0.0, le=2.0)
    binding: Literal["auto", "replace", "guide"] = "auto"
    crf: int | None = Field(default=None, ge=0, le=51)


class LoraItem(BaseModel):
    path: str = Field(..., min_length=1)
    strength: float = Field(default=1.0, ge=-5.0, le=5.0)


class SegmentItem(BaseModel):
    prompt: str = Field(..., min_length=1)
    frames: int | None = Field(default=None, ge=1)


class GenerateParams(BaseModel):
    kind: Literal["generate"] = "generate"
    mode: Literal["distilled", "two-stage", "two-stages-hq", "one-stage", "dfr"] = "distilled"
    model: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1)
    output: str | None = None
    height: int = Field(default=512, ge=64, le=4096)
    width: int = Field(default=768, ge=64, le=4096)
    frames: int | None = Field(default=97, ge=9, le=1025)
    auto_duration: bool = False
    auto_duration_range: str = "1:20"
    frame_rate: float = Field(default=24.0, gt=0.0, le=240.0)
    seed: int = -1
    gemma: str | None = None

    # Images & Prompt Relay
    images: list[ImageAnchor] = Field(default_factory=list)
    segments: list[SegmentItem] = Field(default_factory=list)

    # Steps & Guidance
    steps: int | None = Field(default=None, ge=1, le=200)
    stage1_steps: int | None = Field(default=None, ge=1, le=200)
    stage2_steps: int | None = Field(default=None, ge=1, le=100)
    cfg_scale: float | None = Field(default=None, ge=0.0, le=30.0)
    stg_scale: float | None = Field(default=None, ge=0.0, le=10.0)
    negative_prompt: str | None = None
    nag: bool = False
    nag_scale: float | None = Field(default=None, ge=0.0, le=50.0)
    nag_alpha: float | None = Field(default=None, ge=0.0, le=1.0)
    nag_tau: float | None = Field(default=None, ge=0.0, le=20.0)

    # DFR & 2.5 options
    detailing_lora: str | None = None
    spatial_upscalings: Literal[1, 2] = 1
    temporal_upscalings: Literal[0, 1, 2] = 0
    num_generated_keyframes: int = Field(default=0, ge=0, le=32)
    video_decoder: Literal["conv", "diffusion"] = "conv"
    refine_audio: bool = False
    no_audio: bool = False
    enhance_prompt: bool = False

    # LoRAs & Model overrides
    loras: list[LoraItem] = Field(default_factory=list)
    dev_transformer: str | None = None
    distilled_lora: str | None = None
    distilled_lora_strength: float | None = Field(default=None, ge=0.0, le=2.0)

    # Performance & Memory
    low_ram: bool = False
    tile_frames: int | None = Field(default=None, ge=1)
    tile_spatial: int | None = Field(default=None, ge=1, le=8)
    tile_overlap: int | None = Field(default=None, ge=0, le=32)
    enable_teacache: bool = False
    teacache_thresh: float | None = Field(default=None, ge=0.0, le=5.0)
    compute_dtype: Literal["default", "float16"] = "default"

    # Stepwise preview
    stepwise_preview: bool = False
    stepwise_interval: int = Field(default=2, ge=1, le=50)
    stepwise_frames: int = Field(default=4, ge=1, le=32)


class A2VParams(BaseModel):
    kind: Literal["a2v"] = "a2v"
    mode: Literal["dev", "distilled", "dfr"] = "distilled"
    model: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1)
    audio: str = Field(..., min_length=1)
    audio_start: float = Field(default=0.0, ge=0.0)
    output: str | None = None
    height: int = Field(default=512, ge=64, le=4096)
    width: int = Field(default=768, ge=64, le=4096)
    frames: int = Field(default=97, ge=9, le=1025)
    frame_rate: float = Field(default=24.0, gt=0.0, le=240.0)
    seed: int = -1
    images: list[ImageAnchor] = Field(default_factory=list)
    stage1_steps: int | None = Field(default=None, ge=1, le=200)
    stage2_steps: int | None = Field(default=None, ge=1, le=100)
    cfg_scale: float | None = Field(default=None, ge=0.0, le=30.0)
    stg_scale: float | None = Field(default=None, ge=0.0, le=10.0)
    negative_prompt: str | None = None
    detailing_lora: str | None = None
    enable_teacache: bool = False
    teacache_thresh: float | None = Field(default=None, ge=0.0, le=5.0)
    low_ram: bool = False
    compute_dtype: Literal["default", "float16"] = "default"
    stepwise_preview: bool = False
    stepwise_interval: int = Field(default=2, ge=1, le=50)


class RetakeParams(BaseModel):
    kind: Literal["retake"] = "retake"
    model: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1)
    video: str = Field(..., min_length=1)
    start: int = Field(..., ge=0)
    end: int = Field(..., ge=1)
    output: str | None = None
    distilled: bool = False
    steps: int | None = Field(default=None, ge=1, le=200)
    cfg_scale: float | None = Field(default=None, ge=0.0, le=30.0)
    stg_scale: float | None = Field(default=None, ge=0.0, le=10.0)
    negative_prompt: str | None = None
    no_regen_audio: bool = False
    seed: int = -1
    low_ram: bool = False
    compute_dtype: Literal["default", "float16"] = "default"
    stepwise_preview: bool = False


class ExtendParams(BaseModel):
    kind: Literal["extend"] = "extend"
    model: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1)
    video: str = Field(..., min_length=1)
    extend_frames: int = Field(default=4, ge=1, le=128)
    direction: Literal["after", "before"] = "after"
    distilled: bool = True
    output: str | None = None
    images: list[ImageAnchor] = Field(default_factory=list)
    steps: int | None = Field(default=None, ge=1, le=200)
    cfg_scale: float | None = Field(default=None, ge=0.0, le=30.0)
    stg_scale: float | None = Field(default=None, ge=0.0, le=10.0)
    negative_prompt: str | None = None
    seed: int = -1
    low_ram: bool = False
    compute_dtype: Literal["default", "float16"] = "default"
    stepwise_preview: bool = False


class LipDubParams(BaseModel):
    kind: Literal["lipdub"] = "lipdub"
    model: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1)
    reference_video: str = Field(..., min_length=1)
    lora_path: str = Field(..., min_length=1)
    lora_strength: float = Field(default=1.0, ge=0.0, le=5.0)
    reference_strength: float = Field(default=1.0, ge=0.0, le=2.0)
    stage1_steps: int | None = Field(default=None, ge=1, le=200)
    stage2_steps: int | None = Field(default=None, ge=1, le=100)
    output: str | None = None
    seed: int = -1
    low_ram: bool = False
    compute_dtype: Literal["default", "float16"] = "default"


class ICLoraParams(BaseModel):
    kind: Literal["ic_lora"] = "ic_lora"
    model: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1)
    lora_path: str = Field(..., min_length=1)
    lora_strength: float = Field(default=1.0, ge=-5.0, le=5.0)
    video_conditioning: str = Field(..., min_length=1)
    conditioning_strength: float = Field(default=1.0, ge=0.0, le=2.0)
    output: str | None = None
    height: int = Field(default=512, ge=64, le=4096)
    width: int = Field(default=768, ge=64, le=4096)
    frames: int = Field(default=97, ge=9, le=1025)
    frame_rate: float = Field(default=24.0, gt=0.0, le=240.0)
    images: list[ImageAnchor] = Field(default_factory=list)
    loop_still_references: bool = False
    topology: Literal["two-stage", "stage-2-ic-lora", "single-stage", "upsample-only", "skip-stage-2"] = "two-stage"
    sampler: Literal["euler", "euler_ancestral_cfg_pp"] = "euler"
    negative_prompt: str | None = None
    stage1_steps: int | None = Field(default=None, ge=1, le=200)
    stage2_steps: int | None = Field(default=None, ge=1, le=100)
    dev_transformer: str | None = None
    distilled_lora: str | None = None
    distilled_lora_strength: float | None = Field(default=None, ge=0.0, le=2.0)
    seed: int = -1
    low_ram: bool = False
    compute_dtype: Literal["default", "float16"] = "default"
    stepwise_preview: bool = False


class HDRICLoraParams(BaseModel):
    kind: Literal["hdr_ic_lora"] = "hdr_ic_lora"
    model: str = Field(..., min_length=1)
    input: str = Field(..., min_length=1)
    hdr_lora: str = Field(..., min_length=1)
    text_embeddings: str = Field(..., min_length=1)
    output: str | None = None
    input_colorspace: Literal["srgb_gamma", "srgb", "acescg", "acescct"] = "srgb_gamma"
    exr_colorspace: Literal["srgb_linear", "acescg", "acescct"] = "acescg"
    frame_rate: float | None = Field(default=None, gt=0.0, le=240.0)
    high_quality: bool = False
    no_keyframes: bool = False
    keyframe_strength: float = Field(default=0.95, ge=0.0, le=1.0)
    seed: int = -1
    low_ram: bool = False


class DemosaicParams(BaseModel):
    kind: Literal["demosaic"] = "demosaic"
    model: str = Field(..., min_length=1)
    input: str = Field(..., min_length=1)
    lora: str = Field(..., min_length=1)
    output: str | None = None
    detector: Literal["auto", "grid", "onnx"] = "auto"
    detector_onnx: str | None = None
    mask: str | None = None
    bbox: str | None = None
    prompt: str | None = None
    prompt_embeddings: str | None = None
    two_stage: bool = False
    window_frames: int | None = Field(default=None, ge=9)
    overlap_frames: int | None = Field(default=None, ge=0)
    roi_size: int | None = Field(default=None, ge=64)
    crf: int = Field(default=18, ge=0, le=51)
    no_audio: bool = False
    max_frames: int | None = Field(default=None, ge=1)
    seed: int = -1
    low_ram: bool = False


class AddMosaicParams(BaseModel):
    kind: Literal["add_mosaic"] = "add_mosaic"
    input: str = Field(..., min_length=1)
    output: str | None = None
    random_mosaic: bool = True
    bbox: str | None = None
    block_size: int | None = Field(default=None, ge=2, le=128)
    block_size_range: str | None = None
    blur_sigma: float | None = Field(default=None, ge=0.0, le=20.0)
    mask_output: str | None = None
    crf: int = Field(default=18, ge=0, le=51)
    no_audio: bool = False
    max_frames: int | None = Field(default=None, ge=1)
    seed: int = -1


class SliceParams(BaseModel):
    kind: Literal["slice"] = "slice"
    sources: list[str] = Field(..., min_length=1)
    output: str = Field(..., min_length=1)
    interval: float = Field(default=4.0, gt=0.0, le=120.0)
    res: str = "384x384"
    fps: float = Field(default=24.0, gt=0.0, le=120.0)
    fit: Literal["crop", "pad"] = "crop"
    min_length: float = Field(default=2.0, gt=0.0)
    max_clips: int | None = Field(default=None, ge=1)
    sample: Literal["even", "sequential"] = "even"
    skip_start: float = Field(default=0.0, ge=0.0)
    skip_end: float = Field(default=0.0, ge=0.0)
    caption_template: str | None = None
    crf: int = Field(default=18, ge=0, le=51)


class PreprocessParams(BaseModel):
    kind: Literal["preprocess"] = "preprocess"
    model: str = Field(..., min_length=1)
    videos: str = Field(..., min_length=1)
    output: str = Field(..., min_length=1)
    captions: str | None = None
    caption_ext: str = ".txt"
    height: int | None = Field(default=None, ge=64)
    width: int | None = Field(default=None, ge=64)
    max_frames: int = Field(default=97, ge=9)
    frame_rate: float | None = Field(default=None, gt=0.0)
    with_audio: bool = False
    reference_videos: str | None = None
    reference_height: int | None = Field(default=None, ge=64)
    reference_width: int | None = Field(default=None, ge=64)


class TrainParams(BaseModel):
    kind: Literal["train"] = "train"
    config: str = Field(..., min_length=1)
    low_ram: bool = False


class EnhanceParams(BaseModel):
    kind: Literal["enhance"] = "enhance"
    model: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1)
    mode: Literal["t2v", "i2v"] = "t2v"
    gemma: str | None = None
    seed: int = 10


JobPayload = Annotated[
    GenerateParams
    | A2VParams
    | RetakeParams
    | ExtendParams
    | LipDubParams
    | ICLoraParams
    | HDRICLoraParams
    | DemosaicParams
    | AddMosaicParams
    | SliceParams
    | PreprocessParams
    | TrainParams
    | EnhanceParams,
    Field(discriminator="kind"),
]


class JobRequest(BaseModel):
    params: JobPayload
    label: str | None = None


class JobProgress(BaseModel):
    percent: float = 0.0
    stage: str = ""
    step: int | None = None
    total_steps: int | None = None
    loss: float | None = None
    lr: float | None = None
    peak_memory_gb: float | None = None
    message: str = ""


class JobRecord(BaseModel):
    id: str
    kind: JobKind
    status: JobStatus
    label: str
    params: dict[str, Any]
    display_command: str
    output_path: str | None = None
    stepwise_dir: str | None = None
    stepwise_previews: list[str] = Field(default_factory=list)
    enhanced_prompt: str | None = None
    progress: JobProgress = Field(default_factory=JobProgress)
    error_summary: str | None = None
    exit_code: int | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    started_at: str | None = None
    finished_at: str | None = None


class ModelCapabilities(BaseModel):
    supports_dfr: bool = False
    supports_hdr: bool = False
    supports_auto_duration: bool = False
    supports_diffusion_vae: bool = False
    supports_enhance: bool = False
    supports_teacache: bool = False
    supports_lipdub: bool = False


class ModelPackInfo(BaseModel):
    id: str
    name: str
    path: str
    source: Literal["local", "hf_cache", "bookmark", "remote"] = "local"
    version: Literal["2.5", "2.3", "unknown"] = "unknown"
    quantization: str = "unknown"
    size_gb: float = 0.0
    file_count: int = 0
    files: list[str] = Field(default_factory=list)
    capabilities: ModelCapabilities = Field(default_factory=ModelCapabilities)


class MediaProbeResult(BaseModel):
    exists: bool
    path: str
    kind: Literal["video", "audio", "image", "unknown"] = "unknown"
    size_bytes: int = 0
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    duration: float | None = None
    num_frames: int | None = None
    latent_frames: int | None = None
    has_audio: bool = False


class CommandPreviewResponse(BaseModel):
    valid: bool
    command: str = ""
    argv: list[str] = Field(default_factory=list)
    env_overrides: dict[str, str] = Field(default_factory=dict)
    output_path: str | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
