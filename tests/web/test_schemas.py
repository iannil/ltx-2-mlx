"""Unit tests for ltx_web_mlx Pydantic schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ltx_web_mlx.schemas import JobKind, JobRequest, JobStatus


def test_job_request_discriminates_generate() -> None:
    req = JobRequest(
        params={
            "kind": "generate",
            "mode": "two-stage",
            "model": "/tmp/ltx-2.5-mlx-q8",
            "prompt": "A fox in a sunlit forest",
            "images": [{"path": "start.png", "frame_idx": "0", "strength": 1.0, "binding": "guide"}],
        }
    )
    assert req.params.kind == "generate"
    assert req.params.mode == "two-stage"
    assert len(req.params.images) == 1
    assert req.params.images[0].binding == "guide"


def test_job_request_discriminates_all_core_kinds() -> None:
    samples = [
        {"kind": "a2v", "model": "m", "prompt": "p", "audio": "a.wav"},
        {"kind": "retake", "model": "m", "prompt": "p", "video": "v.mp4", "start": 1, "end": 3},
        {"kind": "extend", "model": "m", "prompt": "p", "video": "v.mp4", "extend_frames": 4},
        {"kind": "lipdub", "model": "m", "prompt": "p", "reference_video": "v.mp4", "lora_path": "l.safetensors"},
        {
            "kind": "ic_lora",
            "model": "m",
            "prompt": "p",
            "lora_path": "l.safetensors",
            "video_conditioning": "depth.mp4",
        },
        {
            "kind": "hdr_ic_lora",
            "model": "m",
            "input": "in.mp4",
            "hdr_lora": "hdr.safetensors",
            "text_embeddings": "emb.safetensors",
        },
        {"kind": "demosaic", "model": "m", "input": "in.mp4", "lora": "l.safetensors"},
        {"kind": "add_mosaic", "input": "in.mp4"},
        {"kind": "slice", "sources": ["a.mp4"], "output": "./clips"},
        {"kind": "preprocess", "model": "m", "videos": "./clips", "output": "./data"},
        {"kind": "train", "config": "lora_t2v.yaml"},
        {"kind": "enhance", "model": "m", "prompt": "sunset"},
    ]
    for payload in samples:
        req = JobRequest(params=payload)
        assert JobKind(req.params.kind) == JobKind(payload["kind"])


def test_job_request_rejects_invalid_bounds() -> None:
    with pytest.raises(ValidationError):
        JobRequest(
            params={
                "kind": "generate",
                "model": "m",
                "prompt": "",
            }
        )

    with pytest.raises(ValidationError):
        JobRequest(
            params={
                "kind": "generate",
                "model": "m",
                "prompt": "valid",
                "images": [{"path": "x.png", "binding": "invalid_binding"}],
            }
        )


def test_job_status_values() -> None:
    assert JobStatus.QUEUED == "queued"
    assert JobStatus.INTERRUPTED == "interrupted"
