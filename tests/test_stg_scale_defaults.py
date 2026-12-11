"""``generate_and_save`` must not override the STG default of ``generate_two_stage``.

The parent ``TI2VidTwoStagesPipeline.generate_and_save`` used to forward its own
``stg_scale=1.0`` unconditionally, which leaked into the HQ subclass (whose
``generate_two_stage`` defaults to 0.0, upstream ``LTX_2_3_HQ_PARAMS`` has no
STG) and cost an extra guidance pass per step. The parent now forwards
``stg_scale`` only when the caller sets it, so each subclass applies its own
default.
"""

from __future__ import annotations

import inspect
from typing import Any

import pytest

from ltx_pipelines_mlx.ti2vid_two_stages import TI2VidTwoStagesPipeline
from ltx_pipelines_mlx.ti2vid_two_stages_hq import TI2VidTwoStagesHQPipeline


def _stubbed_pipeline(cls: type) -> tuple[Any, dict[str, Any]]:
    """Build a pipeline instance without weights and capture the forwarded kwargs.

    Returns the instance and the dict the (stubbed) ``generate_two_stage`` was
    called with.
    """
    pipe = cls.__new__(cls)
    pipe.low_memory = False
    captured: dict[str, Any] = {}

    def fake_generate_two_stage(**kwargs: Any) -> tuple[None, None]:
        captured.update(kwargs)
        return None, None

    pipe.generate_two_stage = fake_generate_two_stage
    pipe._load_decoders = lambda: None
    pipe._decode_and_save_video = lambda *args, **kwargs: "out.mp4"
    return pipe, captured


@pytest.mark.parametrize(
    "cls, expected_default",
    [
        (TI2VidTwoStagesPipeline, 1.0),
        (TI2VidTwoStagesHQPipeline, 0.0),
    ],
)
def test_generate_two_stage_keeps_its_own_stg_default(cls: type, expected_default: float):
    """``generate_two_stage``'s own signature default is unchanged (1.0 standard, 0.0 HQ)."""
    assert inspect.signature(cls.generate_two_stage).parameters["stg_scale"].default == expected_default


@pytest.mark.parametrize("cls", [TI2VidTwoStagesPipeline, TI2VidTwoStagesHQPipeline])
def test_generate_and_save_does_not_forward_an_unset_stg_scale(cls: type):
    """Without an explicit ``stg_scale``, the kwarg is absent from the forwarded kwargs."""
    pipe, captured = _stubbed_pipeline(cls)
    pipe.generate_and_save(prompt="a scene", output_path="out.mp4", frame_rate=24.0)
    assert "stg_scale" not in captured


@pytest.mark.parametrize("cls", [TI2VidTwoStagesPipeline, TI2VidTwoStagesHQPipeline])
def test_generate_and_save_forwards_an_explicit_stg_scale(cls: type):
    """An explicit ``stg_scale`` is forwarded verbatim."""
    pipe, captured = _stubbed_pipeline(cls)
    pipe.generate_and_save(prompt="a scene", output_path="out.mp4", frame_rate=24.0, stg_scale=0.7)
    assert captured["stg_scale"] == 0.7


def test_hq_stage1_sees_zero_stg_scale_by_default():
    """The HQ path ends up with 0.0, the standard path with 1.0, on the same call."""
    for cls, expected in ((TI2VidTwoStagesHQPipeline, 0.0), (TI2VidTwoStagesPipeline, 1.0)):
        pipe, captured = _stubbed_pipeline(cls)
        pipe.generate_and_save(prompt="a scene", output_path="out.mp4", frame_rate=24.0)
        # The kwarg is absent, so the subclass' own default applies.
        default = inspect.signature(cls.generate_two_stage).parameters["stg_scale"].default
        assert default == expected
        assert captured.get("stg_scale", default) == expected
