"""Unit tests for pure CLI command builder and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from ltx_web_mlx.command_builder import CommandValidationError, build_command
from ltx_web_mlx.schemas import JobRequest


def test_build_generate_distilled_with_anchors_and_nag(tmp_path: Path) -> None:
    req = JobRequest(
        params={
            "kind": "generate",
            "mode": "distilled",
            "model": "/models/ltx-2.5-mlx-q8",
            "prompt": "A fox walks through snow",
            "auto_duration": True,
            "auto_duration_range": "2:10",
            "images": [
                {"path": "start.png", "frame_idx": "0", "strength": 1.0, "binding": "auto"},
                {"path": "end.png", "frame_idx": "last", "strength": 0.8, "binding": "guide", "crf": 18},
            ],
            "nag": True,
            "negative_prompt": "blurry, deformed",
            "low_ram": True,
            "compute_dtype": "float16",
            "stepwise_preview": True,
        }
    )
    built = build_command(req, tmp_path, model_version="2.5", executable=["ltx-2-mlx"])
    assert built.argv[:4] == ["ltx-2-mlx", "generate", "--distilled", "--model"]
    assert "--auto-duration" in built.argv
    assert "-f" not in built.argv
    assert "--nag" in built.argv
    assert "--negative-prompt" in built.argv
    assert "--low-ram" in built.argv
    assert "--stepwise-image-output-dir" in built.argv
    assert built.stepwise_dir is not None
    assert built.env_overrides == {"LTX2_COMPUTE_DTYPE": "float16"}
    assert "LTX2_COMPUTE_DTYPE=float16 ltx-2-mlx generate" in built.display_command
    assert built.output_path is not None and built.output_path.endswith(".mp4")


def test_generate_rejects_version_and_mode_mismatches(tmp_path: Path) -> None:
    # 2.3 rejects DFR
    with pytest.raises(CommandValidationError) as exc:
        build_command(
            JobRequest(params={"kind": "generate", "mode": "dfr", "model": "m", "prompt": "p"}),
            tmp_path,
            model_version="2.3",
        )
    assert any("LTX-2.5" in e for e in exc.value.errors)

    # Distilled rejects CFG scale
    with pytest.raises(CommandValidationError) as exc2:
        build_command(
            JobRequest(params={"kind": "generate", "mode": "distilled", "model": "m", "prompt": "p", "cfg_scale": 3.0}),
            tmp_path,
            model_version="2.5",
        )
    assert any("--cfg-scale" in e for e in exc2.value.errors)

    # Distilled rejects negative_prompt without nag
    with pytest.raises(CommandValidationError) as exc3:
        build_command(
            JobRequest(
                params={
                    "kind": "generate",
                    "mode": "distilled",
                    "model": "m",
                    "prompt": "p",
                    "negative_prompt": "blurry",
                }
            ),
            tmp_path,
        )
    assert any("--nag" in e for e in exc3.value.errors)


def test_build_all_other_subcommands(tmp_path: Path) -> None:
    cases = [
        ({"kind": "a2v", "mode": "distilled", "model": "m", "prompt": "sing", "audio": "a.wav"}, "2.5", "a2v"),
        ({"kind": "retake", "model": "m", "prompt": "p", "video": "v.mp4", "start": 1, "end": 4, "distilled": True}, "2.5", "retake"),
        ({"kind": "extend", "model": "m", "prompt": "p", "video": "v.mp4", "extend_frames": 6, "distilled": True}, "2.5", "extend"),
        ({"kind": "lipdub", "model": "m", "prompt": "p", "reference_video": "v.mp4", "lora_path": "l.safetensors"}, "2.3", "lipdub"),
        (
            {
                "kind": "ic_lora",
                "model": "m",
                "prompt": "p",
                "lora_path": "l.safetensors",
                "video_conditioning": "depth.mp4",
                "topology": "single-stage",
                "sampler": "euler_ancestral_cfg_pp",
                "negative_prompt": "ugly",
            },
            "2.5",
            "ic-lora",
        ),
        (
            {
                "kind": "hdr_ic_lora",
                "model": "m",
                "input": "sdr.mp4",
                "hdr_lora": "hdr.safetensors",
                "text_embeddings": "emb.safetensors",
            },
            "2.5",
            "hdr-ic-lora",
        ),
        ({"kind": "demosaic", "model": "m", "input": "m.mp4", "lora": "d.safetensors", "detector": "onnx"}, "2.5", "demosaic"),
        ({"kind": "add_mosaic", "input": "clean.mp4", "random_mosaic": True}, None, "add-mosaic"),
        ({"kind": "slice", "sources": ["a.mp4", "b.mp4"], "output": str(tmp_path / "clips")}, None, "slice"),
        ({"kind": "preprocess", "model": "m", "videos": "./clips", "output": "./data", "with_audio": True}, "2.5", "preprocess"),
        ({"kind": "train", "config": "lora_t2v.yaml", "low_ram": True}, None, "train"),
        ({"kind": "enhance", "model": "m", "prompt": "a cat"}, "2.3", "enhance"),
    ]
    for payload, ver, expected_sub in cases:
        built = build_command(JobRequest(params=payload), tmp_path, model_version=ver, executable=["ltx-2-mlx"])
        assert built.argv[0] == "ltx-2-mlx"
        assert built.argv[1] == expected_sub


def test_off_grid_frame_and_dim_warnings(tmp_path: Path) -> None:
    built = build_command(
        JobRequest(
            params={
                "kind": "generate",
                "mode": "two-stage",
                "model": "m",
                "prompt": "p",
                "frames": 50,
                "height": 500,
                "width": 700,
            }
        ),
        tmp_path,
        model_version="2.5",
    )
    assert len(built.warnings) == 2
    assert any("8k+1" in w for w in built.warnings)
    assert any("multiples of 64" in w for w in built.warnings)
