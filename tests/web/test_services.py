"""Unit tests for ModelScanner, MediaService, and TrainingConfigService."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ltx_web_mlx.media_service import MediaService
from ltx_web_mlx.model_scanner import ModelScanner
from ltx_web_mlx.training_service import TrainingConfigService


def test_model_scanner_detects_25_and_23_packs(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    data = tmp_path / "data"
    hf = tmp_path / "hf_cache"

    # Create a fake 2.5 q8 pack in repo/models/
    p25 = repo / "models" / "ltx-2.5-mlx-q8"
    p25.mkdir(parents=True)
    (p25 / "embedded_config.json").write_text(json.dumps({"transformer": {"ff_bias": False}}), encoding="utf-8")
    (p25 / "quantize_config.json").write_text(json.dumps({"bits": 8}), encoding="utf-8")
    (p25 / "transformer-distilled.safetensors").write_bytes(b"0" * 1024)

    # Create a fake 2.3 bf16 pack in HF cache (also carrying embedded_config.json without ff_bias=false)
    p23 = hf / "models--org--ltx-2.3-mlx" / "snapshots" / "abc123"
    p23.mkdir(parents=True)
    (p23 / "embedded_config.json").write_text(json.dumps({"transformer": {}}), encoding="utf-8")
    (p23 / "split_model.json").write_text("{}", encoding="utf-8")
    (p23 / "transformer-dev.safetensors").write_bytes(b"1" * 2048)

    scanner = ModelScanner(repo_root=repo, data_dir=data, hf_cache_dir=hf)
    models = scanner.list_models()
    assert len(models) == 2

    by_ver = {m.version: m for m in models}
    assert "2.5" in by_ver
    assert by_ver["2.5"].quantization == "q8"
    assert by_ver["2.5"].capabilities.supports_dfr is True
    assert by_ver["2.5"].capabilities.supports_enhance is False

    assert "2.3" in by_ver
    assert by_ver["2.3"].source == "hf_cache"
    assert by_ver["2.3"].capabilities.supports_enhance is True
    assert by_ver["2.3"].capabilities.supports_dfr is False

    # Inspect and bookmark a remote HF repo
    remote = scanner.inspect_model("Lightricks/LTX-2.5-mlx-q4", save=True)
    assert remote.source == "remote"
    assert remote.version == "2.5"
    assert remote.quantization == "q4"
    assert len(scanner.list_models()) == 3


def test_media_service_upload_and_path_guard(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    data = tmp_path / "data"
    repo.mkdir()
    svc = MediaService(repo_root=repo, data_dir=data)

    dest, probe = svc.save_upload("my weird (frame).png", b"\x89PNG\r\n\x1a\n")
    assert dest.is_file()
    assert probe.exists is True
    assert probe.kind == "image"
    assert svc.resolve_allowed_file(str(dest)) == dest.resolve()

    # Path outside allowed roots must be rejected
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    with pytest.raises(PermissionError):
        svc.resolve_allowed_file(str(outside))

    # Unless explicitly whitelisted
    assert svc.resolve_allowed_file(str(outside), allowed_extra={outside}) == outside.resolve()


def test_training_config_service(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    data = tmp_path / "data"
    presets = repo / "packages" / "ltx-trainer" / "configs"
    presets.mkdir(parents=True)
    (presets / "lora_t2v.yaml").write_text("model:\n  path: /models/x\n", encoding="utf-8")

    svc = TrainingConfigService(repo_root=repo, data_dir=data)
    listed = svc.list_configs()
    assert len(listed) == 1
    assert listed[0]["name"] == "lora_t2v.yaml"

    loaded = svc.read_config("lora_t2v.yaml")
    assert loaded["parsed"]["model"]["path"] == "/models/x"

    saved = svc.save_config("custom_run", "steps: 500\nlr: 0.0001\n")
    assert saved["name"] == "custom_run.yaml"
    assert saved["parsed"]["steps"] == 500

    with pytest.raises(ValueError):
        svc.save_config("bad.yaml", "- just a list")
