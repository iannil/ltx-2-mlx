"""The CLI's contract: defaults, required arguments and rejections.

Everything here is parser-level: the argparse tree is built and parsed without
running a command, so no model is loaded and nothing is downloaded. The last
group pins the defaults that live *outside* the parser (the pipeline signatures
and the sigma tables), because those are the values a caller actually gets when
a flag is left out.

The matrix pins what the CLI does today, not what it ought to do: a value that
changes is a contract change and needs a deliberate edit here.
"""

from __future__ import annotations

import argparse
import inspect

import pytest

from ltx_pipelines_mlx.cli import _build_nag_config, _build_parser
from ltx_pipelines_mlx.utils.hdr_media import EXRColorSpace
from ltx_pipelines_mlx.utils.types import ImageGuide, ImageReplace

# --- helpers --------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    """A fresh parser (argparse mutates the tree it parses)."""
    return _build_parser()


def _subparser(name: str) -> argparse.ArgumentParser:
    """The parser of one subcommand."""
    for action in _parser()._actions:
        if isinstance(action, argparse._SubParsersAction):
            return action.choices[name]
    raise AssertionError("no subparsers")


def _parse(argv: list[str]) -> argparse.Namespace:
    """Parse an argument list."""
    return _parser().parse_args(argv)


def _default(subcommand: str, flag: str):
    """The parser-level default of one option of one subcommand."""
    for action in _subparser(subcommand)._actions:
        if flag in action.option_strings:
            return action.default
    raise AssertionError(f"{subcommand} has no {flag}")


def _drop(argv: list[str], flag: str, n_values: int = 1) -> list[str]:
    """Remove ``flag`` and the ``n_values`` tokens after it from ``argv``."""
    index = argv.index(flag)
    return argv[:index] + argv[index + 1 + n_values :]


#: A minimal valid command line per subcommand (long option names, so that a
#: single flag can be dropped from it).
BASE_ARGV: dict[str, list[str]] = {
    "generate": [
        "generate",
        "--model",
        "test/pack",
        "--prompt",
        "a scene",
        "--output",
        "out.mp4",
        "--frame-rate",
        "24",
    ],
    "a2v": [
        "a2v",
        "--model",
        "test/pack",
        "--prompt",
        "a scene",
        "--output",
        "out.mp4",
        "--frame-rate",
        "24",
        "--audio",
        "a.wav",
    ],
    "retake": [
        "retake",
        "--model",
        "test/pack",
        "--prompt",
        "a scene",
        "--output",
        "out.mp4",
        "--video",
        "src.mp4",
        "--start",
        "1",
        "--end",
        "2",
    ],
    "extend": [
        "extend",
        "--model",
        "test/pack",
        "--prompt",
        "a scene",
        "--output",
        "out.mp4",
        "--video",
        "src.mp4",
        "--extend-frames",
        "2",
    ],
    "ic-lora": [
        "ic-lora",
        "--model",
        "test/pack",
        "--prompt",
        "a scene",
        "--output",
        "out.mp4",
        "--frame-rate",
        "24",
        "--lora",
        "l.safetensors",
        "1.0",
        "--video-conditioning",
        "c.mp4",
        "1.0",
    ],
    "lipdub": [
        "lipdub",
        "--model",
        "test/pack",
        "--prompt",
        "a scene",
        "--output",
        "out.mp4",
        "--reference-video",
        "src.mp4",
        "--lora",
        "l.safetensors",
        "1.0",
    ],
    "hdr-ic-lora": [
        "hdr-ic-lora",
        "--model",
        "test/pack",
        "--input",
        "src.mp4",
        "--output-path",
        "out.mp4",
        "--hdr-lora",
        "h.safetensors",
        "--text-embeddings",
        "e.safetensors",
    ],
    "demosaic": ["demosaic", "--model", "test/pack", "--input", "src.mp4", "--output", "out.mp4"],
    "add-mosaic": ["add-mosaic", "--input", "src.mp4", "--output", "out.mp4"],
    "enhance": ["enhance", "--prompt", "a scene"],
    "info": ["info", "--model", "test/pack"],
    "train": ["train", "--config", "c.yaml"],
    "preprocess": ["preprocess", "--model", "test/pack", "--videos", "vids", "--output", "data"],
    "slice": ["slice", "src.mp4", "--output", "out"],
}


# --- --model -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "subcommand",
    ["generate", "a2v", "ic-lora", "retake", "extend", "lipdub", "hdr-ic-lora", "demosaic", "info", "preprocess"],
)
def test_model_has_no_default(subcommand):
    """No subcommand ships a default pack: ``--model`` must point at one."""
    assert _default(subcommand, "--model") is None


# --- defaults --------------------------------------------------------------------------------


def test_generate_defaults():
    """``generate`` leaves every step / guidance value unset (the pipeline owns the default)."""
    args = _parse(BASE_ARGV["generate"])
    assert (args.height, args.width) == (480, 704)
    assert args.frames is None, "generate resolves --frames at runtime (auto-duration on 2.5 packs)"
    assert args.stage1_steps is None
    assert args.stage2_steps is None
    assert args.steps is None, "the one-stage step count is resolved by the pipeline"
    assert args.cfg_scale is None
    assert args.stg_scale is None
    assert args.seed == -1, "-1 means a random seed, resolved in main()"
    assert args.model == "test/pack"
    assert args.gemma == "mlx-community/gemma-3-12b-it-4bit"
    assert (args.tile_frames, args.tile_spatial, args.tile_overlap) == (1, 1, 2)
    assert (args.spatial_upscalings, args.temporal_upscalings) == (1, 0)
    assert args.distilled_lora_strength == 1.0
    assert args.num_generated_keyframes == 0
    assert args.video_decoder == "conv"
    assert args.relay_epsilon == 1e-3
    assert args.relay_strength == 1.0
    assert args.relay_audio_strength is None
    assert args.relay_audio_epsilon is None
    assert args.nag is False
    assert (args.nag_scale, args.nag_alpha, args.nag_tau) == (None, None, None)
    assert args.nag_video_only is False
    assert args.no_audio is False
    assert args.low_ram is False
    assert args.quiet is False
    assert args.enable_teacache is False
    assert args.teacache_thresh is None
    assert args.dev_transformer == "transformer-dev.safetensors"
    assert args.distilled_lora is None
    assert args.enhance_prompt is False
    assert args.auto_duration is None
    assert args.negative_prompt is None


def test_a2v_defaults():
    args = _parse(BASE_ARGV["a2v"])
    assert (args.height, args.width) == (480, 704)
    assert args.frames == 97, "a2v keeps the historical 97-frame default"
    assert args.audio_start == 0.0
    assert args.stage1_steps is None
    assert args.stage2_steps is None
    assert args.cfg_scale is None
    assert args.stg_scale is None
    assert args.enable_teacache is False
    assert args.teacache_thresh is None
    assert args.distilled is False
    assert args.dfr is False


def test_retake_defaults():
    args = _parse(BASE_ARGV["retake"])
    assert args.steps is None
    assert args.cfg_scale is None
    assert args.stg_scale is None
    assert args.negative_prompt is None
    assert args.no_regen_audio is False
    assert args.low_ram is False


def test_extend_defaults():
    args = _parse(BASE_ARGV["extend"])
    assert args.direction == "after"
    assert args.steps is None
    assert args.cfg_scale is None
    assert args.stg_scale is None
    assert args.negative_prompt is None


def test_ic_lora_defaults():
    args = _parse(BASE_ARGV["ic-lora"])
    assert (args.height, args.width) == (480, 704)
    assert args.frames == 97
    assert args.conditioning_strength == 1.0
    assert args.sampler == "euler"
    assert args.loop_still_references is False
    assert args.skip_stage_2 is False
    assert args.upsample_only is False
    assert args.refine_steps is None
    assert args.single_stage is False
    assert args.stage_2_ic_lora is False
    assert args.dev_transformer is None
    assert args.distilled_lora == "ltx-2.3-22b-distilled-lora-384-1.1.safetensors"
    assert args.distilled_lora_strength == 0.5
    assert args.negative_prompt is None


def test_lipdub_defaults():
    args = _parse(BASE_ARGV["lipdub"])
    assert (args.height, args.width) == (480, 704)
    assert args.reference_strength == 1.0
    assert args.stage1_steps is None
    assert args.stage2_steps is None
    assert args.low_ram is False


def test_hdr_ic_lora_defaults():
    args = _parse(BASE_ARGV["hdr-ic-lora"])
    assert args.model == "test/pack", "--model is explicit; no default pack exists"
    assert args.input_colorspace == "srgb_gamma"
    assert args.exr_colorspace == EXRColorSpace.ACESCG
    assert args.frame_rate is None, "the container fps is used for MP4/MOV"
    assert args.seed == -1
    assert args.high_quality is False
    assert args.no_keyframes is False
    assert args.keyframe_strength == 0.95
    assert args.quiet is False
    assert args.low_ram is False


def test_enhance_defaults():
    args = _parse(BASE_ARGV["enhance"])
    assert args.mode == "t2v"
    assert args.seed == 10
    assert args.gemma == "mlx-community/gemma-3-12b-it-4bit"


def test_info_defaults():
    assert _parse(BASE_ARGV["info"]).model == "test/pack"


def test_train_defaults():
    args = _parse(BASE_ARGV["train"])
    assert args.low_ram is False


def test_preprocess_defaults():
    args = _parse(BASE_ARGV["preprocess"])
    assert args.model == "test/pack"
    assert args.gemma == "mlx-community/gemma-3-12b-it-4bit"
    assert args.height is None and args.width is None, "keep the source size"
    assert args.max_frames == 97
    assert args.captions is None
    assert args.caption_ext == ".txt"
    assert args.with_audio is False
    assert args.frame_rate is None
    assert args.reference_videos is None
    assert args.reference_height is None and args.reference_width is None


def test_demosaic_defaults():
    args = _parse(BASE_ARGV["demosaic"])
    assert args.model == "test/pack"
    assert args.gemma == "mlx-community/gemma-3-12b-it-4bit"
    assert args.lora == []
    assert args.mask is None
    assert args.bbox is None
    assert args.detector == "auto"
    assert args.detector_onnx is None
    assert args.roi_size == 512
    assert args.window_frames == 33
    assert args.overlap_frames == 8
    assert args.two_stage is False
    assert args.low_ram is False
    assert args.no_audio is False
    assert args.seed == 42


def test_add_mosaic_defaults():
    args = _parse(BASE_ARGV["add-mosaic"])
    assert args.bbox is None
    assert args.random_mosaic is False
    assert args.block_size == 16
    assert args.blur_sigma == 0.0
    assert args.mask_output is None
    assert args.crf == 18
    assert args.no_audio is False


def test_slice_defaults():
    args = _parse(BASE_ARGV["slice"])
    assert args.sources == ["src.mp4"]
    assert args.interval == 4.0
    assert args.timecodes is None
    assert args.res == "384x384"
    assert args.fps == 24.0
    assert args.fit == "crop"
    assert args.min_length == 2.0
    assert args.max_clips is None
    assert args.sample == "even"
    assert args.skip_start == 0.0
    assert args.skip_end == 0.0
    assert args.caption_template is None
    assert args.crf == 18


# --- required arguments ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "subcommand, flag, n_values",
    [
        ("generate", "--prompt", 1),
        ("generate", "--output", 1),
        ("generate", "--frame-rate", 1),
        ("a2v", "--prompt", 1),
        ("a2v", "--output", 1),
        ("a2v", "--frame-rate", 1),
        ("a2v", "--audio", 1),
        ("retake", "--prompt", 1),
        ("retake", "--output", 1),
        ("retake", "--video", 1),
        ("retake", "--start", 1),
        ("retake", "--end", 1),
        ("extend", "--prompt", 1),
        ("extend", "--output", 1),
        ("extend", "--video", 1),
        ("extend", "--extend-frames", 1),
        ("ic-lora", "--prompt", 1),
        ("ic-lora", "--output", 1),
        ("ic-lora", "--frame-rate", 1),
        ("ic-lora", "--lora", 2),
        ("ic-lora", "--video-conditioning", 2),
        ("lipdub", "--prompt", 1),
        ("lipdub", "--output", 1),
        ("lipdub", "--reference-video", 1),
        ("lipdub", "--lora", 2),
        ("hdr-ic-lora", "--input", 1),
        ("hdr-ic-lora", "--output-path", 1),
        ("hdr-ic-lora", "--hdr-lora", 1),
        ("hdr-ic-lora", "--text-embeddings", 1),
        ("demosaic", "--input", 1),
        ("demosaic", "--output", 1),
        ("add-mosaic", "--input", 1),
        ("add-mosaic", "--output", 1),
        ("enhance", "--prompt", 1),
        ("train", "--config", 1),
        ("preprocess", "--videos", 1),
        ("preprocess", "--output", 1),
        ("slice", "--output", 1),
    ],
)
def test_required_arguments(subcommand: str, flag: str, n_values: int):
    """Dropping a required option makes the parser exit with status 2."""
    argv = _drop(BASE_ARGV[subcommand], flag, n_values)
    with pytest.raises(SystemExit) as excinfo:
        _parse(argv)
    assert excinfo.value.code == 2


def test_slice_requires_at_least_one_source():
    """``slice`` takes its sources as positional arguments."""
    with pytest.raises(SystemExit) as excinfo:
        _parse(["slice", "-o", "out"])
    assert excinfo.value.code == 2


# --- parser-level rejections ------------------------------------------------------------------


def _reject(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    """Assert that a command line is refused by the parser (exit status 2)."""
    with pytest.raises(SystemExit) as excinfo:
        _parse(argv)
    assert excinfo.value.code == 2
    capsys.readouterr()  # argparse writes the usage message to stderr


@pytest.mark.parametrize(
    "argv",
    [
        # choices
        [*BASE_ARGV["generate"], "--video-decoder", "bogus"],
        [*BASE_ARGV["generate"], "--spatial-upscalings", "3"],
        [*BASE_ARGV["generate"], "--temporal-upscalings", "3"],
        [*BASE_ARGV["extend"], "--direction", "sideways"],
        [*BASE_ARGV["ic-lora"], "--sampler", "bogus"],
        [*BASE_ARGV["slice"], "--fit", "stretch"],
        [*BASE_ARGV["slice"], "--sample", "random"],
        [*BASE_ARGV["enhance"], "--mode", "bogus"],
        [*BASE_ARGV["hdr-ic-lora"], "--input-colorspace", "bogus"],
        [*BASE_ARGV["demosaic"], "--detector", "bogus"],
        # typed choices
        [*BASE_ARGV["hdr-ic-lora"], "--exr-colorspace", "bogus"],
        # argument arity
        [*BASE_ARGV["generate"], "--diffvae-tile", "10", "64"],
        [*BASE_ARGV["generate"], "--lora", "only-one"],
        [*BASE_ARGV["demosaic"], "--lora", "only-one"],
        # the variadic actions
        [*BASE_ARGV["generate"], "--image", "a.png", "0"],
        [*BASE_ARGV["generate"], "--image", "a.png", "0", "1.0", "bogus"],
        [*BASE_ARGV["generate"], "--segment", "a red car", "0"],
        [*BASE_ARGV["generate"], "--segment", "a", "b", "c"],
    ],
    ids=[
        "video-decoder",
        "spatial-upscalings",
        "temporal-upscalings",
        "direction",
        "sampler",
        "fit",
        "sample",
        "mode",
        "input-colorspace",
        "demosaic-detector",
        "exr-colorspace",
        "diffvae-tile-arity",
        "lora-arity",
        "demosaic-lora-arity",
        "image-arity",
        "image-binding",
        "segment-length",
        "segment-arity",
    ],
)
def test_invalid_values_are_rejected(argv: list[str], capsys: pytest.CaptureFixture[str]):
    _reject(argv, capsys)


def test_image_binding_forms():
    """``--image`` accepts PATH, PATH FRAME STRENGTH, and the binding / CRF variants."""
    args = _parse([*BASE_ARGV["generate"], "--image", "a.png"])
    assert len(args.images) == 1
    assert args.images[0].path == "a.png"
    assert args.images[0].frame_idx == 0
    assert args.images[0].strength == 1.0
    assert isinstance(args.images[0].binding, ImageReplace), "frame 0 replaces the first latent"

    args = _parse([*BASE_ARGV["generate"], "--image", "a.png", "24", "0.7", "guide"])
    assert args.images[0].frame_idx == 24
    assert args.images[0].strength == 0.7
    assert isinstance(args.images[0].binding, ImageGuide)

    args = _parse([*BASE_ARGV["generate"], "--image", "a.png", "24", "0.7", "guide", "18"])
    assert args.images[0].crf == 18


# --- CLI-level validation that needs no model --------------------------------------------------


def test_nag_flags_need_nag(capsys: pytest.CaptureFixture[str]):
    """``--nag-*`` without ``--nag`` is refused before anything is loaded."""
    args = _parse([*BASE_ARGV["generate"], "--nag-scale", "5"])
    with pytest.raises(SystemExit):
        _build_nag_config(args)
    capsys.readouterr()


def test_nag_needs_a_negative_prompt(capsys: pytest.CaptureFixture[str]):
    args = _parse([*BASE_ARGV["generate"], "--nag"])
    with pytest.raises(SystemExit):
        _build_nag_config(args)
    capsys.readouterr()


def test_nag_is_refused_on_the_cfg_modes(capsys: pytest.CaptureFixture[str]):
    args = _parse([*BASE_ARGV["generate"], "--nag", "--negative-prompt", "blurry"])
    with pytest.raises(SystemExit):
        _build_nag_config(args)
    capsys.readouterr()


# --- the defaults that live outside the parser -------------------------------------------------


def test_two_stage_pipeline_defaults():
    """The stage-1 defaults of the two-stage pipelines (the CLI leaves them unset)."""
    from ltx_pipelines_mlx.ti2vid_two_stages import TI2VidTwoStagesPipeline
    from ltx_pipelines_mlx.ti2vid_two_stages_hq import TI2VidTwoStagesHQPipeline

    standard = inspect.signature(TI2VidTwoStagesPipeline.generate_two_stage).parameters
    assert standard["stage1_steps"].default == 30
    assert standard["cfg_scale"].default == 3.0
    assert standard["stg_scale"].default == 1.0

    hq = inspect.signature(TI2VidTwoStagesHQPipeline.generate_two_stage).parameters
    assert hq["stage1_steps"].default == 15
    assert hq["cfg_scale"].default == 3.0
    assert hq["stg_scale"].default == 0.0


def test_distilled_and_stage_2_tables():
    """The fixed distilled tables: 8 stage-1 steps and 3 stage-2 steps."""
    from ltx_pipelines_mlx.scheduler import DISTILLED_SIGMAS, STAGE_2_SIGMAS

    assert len(DISTILLED_SIGMAS) - 1 == 8
    assert len(STAGE_2_SIGMAS) - 1 == 3
    assert DISTILLED_SIGMAS[-1] == 0.0
    assert STAGE_2_SIGMAS[-1] == 0.0


def test_a2v_pipeline_defaults():
    from ltx_pipelines_mlx.a2vid_two_stage import A2VidPipelineTwoStage

    parameters = inspect.signature(A2VidPipelineTwoStage.generate_two_stage).parameters
    assert parameters["stage1_steps"].default == 30
    assert parameters["cfg_scale"].default == 3.0
    assert parameters["stg_scale"].default == 1.0
