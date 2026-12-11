"""Tests for the video-to-video guard: missing ``reference_latents/`` fails fast.

``VideoToVideoStrategy`` reads ``reference_latents/`` (produced by
``ltx-2-mlx preprocess --reference-videos``), so a video-to-video config must
be refused up front before loading models when that directory is missing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ltx_trainer_mlx.config import LtxTrainerConfig, ReferenceLatentsUnavailableError


def _v2v_config(model_dir: Path, data_root: Path) -> LtxTrainerConfig:
    """A video-to-video config with validation off (so only the guard can fire)."""
    return LtxTrainerConfig(
        model={"model_path": str(model_dir)},
        lora={"rank": 4, "alpha": 4},
        training_strategy={"name": "video_to_video", "generate_audio": False},
        data={"preprocessed_data_root": str(data_root)},
        validation={"interval": None},
    )


@pytest.fixture()
def model_dir(tmp_path: Path) -> Path:
    d = tmp_path / "model"
    d.mkdir()
    (d / "transformer.safetensors").touch()
    return d


class TestVideoToVideoGuard:
    """The config refuses a video-to-video run without reference latents."""

    def test_missing_directory_is_refused(self, model_dir: Path, tmp_path: Path) -> None:
        data_root = tmp_path / "data"
        (data_root / ".precomputed" / "latents").mkdir(parents=True)

        with pytest.raises(ReferenceLatentsUnavailableError) as excinfo:
            _v2v_config(model_dir, data_root)

        message = str(excinfo.value)
        assert str(data_root / ".precomputed" / "reference_latents") in message
        # The message must say what is missing and point to `preprocess --reference-videos`.
        assert "--reference-videos" in message
        assert "ltx-2-mlx preprocess" in message
        assert "VAE encoder" in message

    def test_directory_present_is_accepted(self, model_dir: Path, tmp_path: Path) -> None:
        data_root = tmp_path / "data"
        (data_root / ".precomputed" / "reference_latents").mkdir(parents=True)

        config = _v2v_config(model_dir, data_root)

        assert config.training_strategy.name == "video_to_video"

    def test_precomputed_root_given_directly(self, model_dir: Path, tmp_path: Path) -> None:
        """``PrecomputedDataset`` also accepts the ``.precomputed`` dir itself."""
        precomputed = tmp_path / "data" / ".precomputed"
        precomputed.mkdir(parents=True)

        with pytest.raises(ReferenceLatentsUnavailableError):
            _v2v_config(model_dir, precomputed)

        (precomputed / "reference_latents").mkdir()
        assert _v2v_config(model_dir, precomputed).training_strategy.name == "video_to_video"

    def test_missing_data_root_is_refused(self, model_dir: Path, tmp_path: Path) -> None:
        with pytest.raises(ReferenceLatentsUnavailableError):
            _v2v_config(model_dir, tmp_path / "does-not-exist")

    def test_text_to_video_is_unaffected(self, model_dir: Path, tmp_path: Path) -> None:
        """The guard only applies to the video-to-video strategy."""
        config = LtxTrainerConfig(
            model={"model_path": str(model_dir)},
            lora={"rank": 4, "alpha": 4},
            data={"preprocessed_data_root": str(tmp_path / "data")},
        )

        assert config.training_strategy.name == "text_to_video"

    def test_shipped_v2v_config_mentions_reference_preprocessing(self) -> None:
        path = Path(__file__).resolve().parents[1] / "packages" / "ltx-trainer" / "configs" / "lora_v2v.yaml"
        header = path.read_text()
        assert "reference_latents" in header
        assert "--reference-videos" in header
