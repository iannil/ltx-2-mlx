"""Tests for the trainer config fields that used to be declared but never read.

Covers ``checkpoints.precision``, ``lora.dropout``, ``validation.videos_per_prompt``,
the strategy metadata written next to a checkpoint, and the removal of
``data.num_dataloader_workers``. No weights are loaded: the trainer is built with
``object.__new__`` and only the attributes the unit under test needs are set.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import pytest
import yaml
from pydantic import ValidationError
from safetensors import safe_open

from ltx_trainer_mlx import trainer as trainer_module
from ltx_trainer_mlx.config import DataConfig, LoraConfig, LtxTrainerConfig, ModelConfig, ValidationConfig
from ltx_trainer_mlx.trainer import LtxvTrainer, _create_lora_linear, _resolve_checkpoint_dtype

REPO_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_CONFIGS = sorted((REPO_ROOT / "packages" / "ltx-trainer" / "configs").glob("*.yaml"))


def _config(tmp_path: Path, **overrides: Any) -> LtxTrainerConfig:
    """Build a minimal valid config rooted in ``tmp_path``."""
    model_dir = tmp_path / "model"
    model_dir.mkdir(exist_ok=True)
    data: dict[str, Any] = {"preprocessed_data_root": str(tmp_path / "data")}
    data.update(overrides.pop("data", {}))
    validation: dict[str, Any] = overrides.pop("validation", {})
    checkpoints: dict[str, Any] = overrides.pop("checkpoints", {})
    lora_override = overrides.pop("lora", {})
    if lora_override is None:
        lora = None
    else:
        lora_kwargs: dict[str, Any] = {"rank": 4, "alpha": 8, "target_modules": ["to_q"]}
        lora_kwargs.update(lora_override)
        lora = LoraConfig(**lora_kwargs)
    return LtxTrainerConfig(
        model=ModelConfig(model_path=model_dir, **overrides.pop("model", {})),
        lora=lora,
        data=DataConfig(**data),
        validation=ValidationConfig(**validation),
        **({"checkpoints": checkpoints} if checkpoints else {}),
        **overrides,
    )


def _bare_trainer(config: LtxTrainerConfig, transformer: nn.Module) -> LtxvTrainer:
    """An ``LtxvTrainer`` with only the attributes the units under test read."""
    trainer = object.__new__(LtxvTrainer)
    trainer._config = config
    trainer._transformer = transformer
    trainer._global_step = 7
    trainer._checkpoint_paths = []
    return trainer


class _TinyLoRAModel(nn.Module):
    """A module with a single LoRA-targetable linear."""

    def __init__(self, in_dims: int = 4, out_dims: int = 6) -> None:
        super().__init__()
        self.to_q = nn.Linear(in_dims, out_dims, bias=False)


# ---------------------------------------------------------------------------
# checkpoints.precision
# ---------------------------------------------------------------------------


class TestCheckpointPrecision:
    """``checkpoints.precision`` is honoured when a checkpoint is written."""

    def test_auto_keeps_the_previous_behaviour(self) -> None:
        """``auto``: LoRA deltas in float32, full weights in their own dtype."""
        assert _resolve_checkpoint_dtype("auto", is_lora=True) == mx.float32
        assert _resolve_checkpoint_dtype("auto", is_lora=False) is None

    def test_explicit_dtypes(self) -> None:
        assert _resolve_checkpoint_dtype("bfloat16", is_lora=True) == mx.bfloat16
        assert _resolve_checkpoint_dtype("float32", is_lora=False) == mx.float32

    def test_unknown_precision_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown checkpoint precision"):
            _resolve_checkpoint_dtype("float16", is_lora=True)

    @pytest.mark.parametrize(
        ("precision", "expected"),
        [("auto", "float32"), ("float32", "float32"), ("bfloat16", "bfloat16")],
    )
    def test_lora_checkpoint_is_written_in_the_configured_dtype(
        self, tmp_path: Path, precision: str, expected: str
    ) -> None:
        config = _config(tmp_path, checkpoints={"precision": precision})
        trainer = _bare_trainer(config, _TinyLoRAModel())
        trainer._setup_lora()

        saved = trainer._save_checkpoint()

        tensors = mx.load(str(saved))
        assert tensors, "no tensors written"
        assert all(str(value.dtype).endswith(expected) for value in tensors.values())
        assert all(key.startswith("diffusion_model.") for key in tensors)

    def test_full_checkpoint_auto_keeps_the_native_dtype(self, tmp_path: Path) -> None:
        """``auto`` on a full-model checkpoint writes the parameters' own dtype."""
        config = _config(tmp_path, model={"training_mode": "full"}, lora=None)
        model = _TinyLoRAModel()
        model.to_q.weight = model.to_q.weight.astype(mx.bfloat16)
        trainer = _bare_trainer(config, model)

        saved = trainer._save_checkpoint()

        tensors = mx.load(str(saved))
        assert tensors["to_q.weight"].dtype == mx.bfloat16

    def test_full_checkpoint_float32_casts(self, tmp_path: Path) -> None:
        config = _config(tmp_path, model={"training_mode": "full"}, lora=None, checkpoints={"precision": "float32"})
        model = _TinyLoRAModel()
        model.to_q.weight = model.to_q.weight.astype(mx.bfloat16)
        trainer = _bare_trainer(config, model)

        saved = trainer._save_checkpoint()

        assert mx.load(str(saved))["to_q.weight"].dtype == mx.float32


class TestCheckpointMetadata:
    """The strategy's ``get_checkpoint_metadata`` lands in the safetensors header."""

    def test_strategy_metadata_is_written(self, tmp_path: Path) -> None:
        class _Strategy:
            def get_checkpoint_metadata(self) -> dict[str, Any]:
                return {"reference_downscale_factor": 2}

        config = _config(tmp_path)
        trainer = _bare_trainer(config, _TinyLoRAModel())
        trainer._setup_lora()
        trainer._training_strategy = _Strategy()

        saved = trainer._save_checkpoint()

        with safe_open(str(saved), framework="numpy") as f:
            metadata = f.metadata() or {}
        assert json.loads(metadata["reference_downscale_factor"]) == 2

    def test_no_strategy_writes_no_metadata(self, tmp_path: Path) -> None:
        config = _config(tmp_path)
        trainer = _bare_trainer(config, _TinyLoRAModel())
        trainer._setup_lora()

        saved = trainer._save_checkpoint()

        with safe_open(str(saved), framework="numpy") as f:
            assert not f.metadata()


# ---------------------------------------------------------------------------
# lora.dropout
# ---------------------------------------------------------------------------


class TestLoraDropout:
    """``lora.dropout`` reaches the mlx-lm adapter.

    The adapter's dropout is only observable when the LoRA branch contributes
    (``lora_b`` starts at zero), so the tests give it non-zero weights and
    compare two forward passes.
    """

    @staticmethod
    def _with_live_lora(lora: nn.Module) -> nn.Module:
        lora.lora_b = mx.random.normal(lora.lora_b.shape)
        return lora

    def test_create_lora_linear_applies_dropout_in_training_mode(self) -> None:
        lora = _create_lora_linear(input_dims=4, output_dims=6, rank=4, alpha=8, dropout=0.5, bias=False)
        lora.linear = nn.Linear(4, 6, bias=False)
        self._with_live_lora(lora)
        assert lora.scale == pytest.approx(2.0)

        x = mx.ones((2, 4))
        assert not mx.array_equal(lora(x), lora(x))  # dropout is active while training

        lora.eval()
        assert mx.array_equal(lora(x), lora(x))  # and is the identity when evaluating

    def test_setup_lora_uses_the_configured_dropout(self, tmp_path: Path) -> None:
        config = _config(tmp_path, lora={"dropout": 0.5})
        trainer = _bare_trainer(config, _TinyLoRAModel())
        trainer._setup_lora()
        adapted = self._with_live_lora(trainer._transformer.to_q)

        x = mx.ones((2, 4))
        assert not mx.array_equal(adapted(x), adapted(x))

    def test_default_dropout_is_zero(self, tmp_path: Path) -> None:
        config = _config(tmp_path)
        trainer = _bare_trainer(config, _TinyLoRAModel())
        trainer._setup_lora()
        adapted = self._with_live_lora(trainer._transformer.to_q)

        x = mx.ones((2, 4))
        assert mx.array_equal(adapted(x), adapted(x))


# ---------------------------------------------------------------------------
# validation.videos_per_prompt
# ---------------------------------------------------------------------------


class TestVideosPerPrompt:
    """``validation.videos_per_prompt`` renders N videos per prompt."""

    @staticmethod
    def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, videos_per_prompt: int, prompts: list[str]):
        configs: list[Any] = []

        class _FakeSampler:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

            def generate(self, config: Any) -> tuple[mx.array, None]:
                configs.append(config)
                return mx.zeros((3, 1, 2, 2)), None

        monkeypatch.setattr(trainer_module, "ValidationSampler", _FakeSampler)
        saved: list[tuple[Path, Any]] = []
        monkeypatch.setattr(trainer_module, "save_video", lambda **kwargs: saved.append((kwargs["output_path"], 1)))
        monkeypatch.setattr(trainer_module, "save_image", lambda video, path: saved.append((path, 0)))

        config = _config(tmp_path, validation={"prompts": prompts, "videos_per_prompt": videos_per_prompt})
        trainer = _bare_trainer(config, _TinyLoRAModel())
        trainer._vae_decoder = object()
        trainer._vae_encoder = None
        trainer._audio_vae = None
        trainer._vocoder = None
        trainer._cached_validation_embeddings = None

        paths = trainer._sample_videos(trainer_module.TrainingProgress(enabled=False, total_steps=1))
        return paths or [], configs, [path for path, _ in saved]

    def test_renders_n_videos_per_prompt(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        paths, configs, _ = self._run(tmp_path, monkeypatch, videos_per_prompt=3, prompts=["a", "b"])

        assert len(paths) == 6
        assert [c.prompt for c in configs] == ["a", "a", "a", "b", "b", "b"]
        # The first render of each prompt is the configured seed; the rest are seed + n.
        assert [c.seed for c in configs] == [42, 43, 44, 42, 43, 44]
        assert [p.name for p in paths] == [
            "step_000007_1_1.mp4",
            "step_000007_1_2.mp4",
            "step_000007_1_3.mp4",
            "step_000007_2_1.mp4",
            "step_000007_2_2.mp4",
            "step_000007_2_3.mp4",
        ]

    def test_single_video_keeps_the_previous_file_names(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        paths, configs, _ = self._run(tmp_path, monkeypatch, videos_per_prompt=1, prompts=["a", "b"])

        assert [p.name for p in paths] == ["step_000007_1.mp4", "step_000007_2.mp4"]
        assert [c.seed for c in configs] == [42, 42]


# ---------------------------------------------------------------------------
# data.num_dataloader_workers (removed)
# ---------------------------------------------------------------------------


class TestRemovedDataloaderWorkers:
    """``data.num_dataloader_workers`` no longer exists."""

    def test_field_is_gone(self) -> None:
        assert "num_dataloader_workers" not in DataConfig.model_fields

    def test_config_rejects_the_removed_key(self, tmp_path: Path) -> None:
        """The config model forbids extras, so a YAML still setting it now fails."""
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        with pytest.raises(ValidationError):
            LtxTrainerConfig(
                model=ModelConfig(model_path=model_dir),
                data=DataConfig(preprocessed_data_root=str(tmp_path), num_dataloader_workers=4),
            )

    def test_shipped_configs_do_not_set_it(self) -> None:
        assert SHIPPED_CONFIGS, "no shipped trainer configs found"
        for path in SHIPPED_CONFIGS:
            data = yaml.safe_load(path.read_text()).get("data", {})
            assert "num_dataloader_workers" not in data, f"{path.name} still sets the removed field"
