"""``LTX_2_3_PARAMS`` / ``LTX_2_3_HQ_PARAMS`` must equal the guidance params the pipelines build.

The two constants in ``ltx_pipelines_mlx.utils.constants`` are the named form of the
``MultiModalGuiderParams`` the pipelines construct inline when the caller passes none (decision D6
keeps them rather than deleting them). No pipeline reads their guider params, so nothing would
notice them drifting from the pipelines. This test reads the inline construction out of the
pipelines' own source and rebuilds it, so a change on either side fails here.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from typing import Any

import pytest

from ltx_core_mlx.components.guiders import MultiModalGuiderParams
from ltx_pipelines_mlx.ti2vid_one_stage import TI2VidOneStagePipeline
from ltx_pipelines_mlx.ti2vid_two_stages import TI2VidTwoStagesPipeline
from ltx_pipelines_mlx.ti2vid_two_stages_hq import TI2VidTwoStagesHQPipeline
from ltx_pipelines_mlx.utils.constants import LTX_2_3_HQ_PARAMS, LTX_2_3_PARAMS


def _inline_guider_params(pipeline: type, method_name: str, target: str) -> MultiModalGuiderParams:
    """Rebuild the ``MultiModalGuiderParams`` ``pipeline.<method_name>`` assigns to ``target``.

    The method builds them inside ``if <target> is None:`` blocks, from literals for most fields
    and from its own ``cfg_scale`` / ``stg_scale`` arguments for the rest. Both are read from the
    method itself (its AST and its signature defaults), so the test follows the pipeline rather
    than a copy of it.

    Args:
        pipeline: The pipeline class to read.
        method_name: The method that builds the params (``generate_two_stage`` for the two-stage
            pipelines, ``generate_one_stage_dev`` for the one-stage one).
        target: The local the params are assigned to (``video_guider_params`` /
            ``audio_guider_params``).

    Returns:
        The params the method constructs with its default arguments.

    Raises:
        AssertionError: The method does not assign ``target`` exactly once from a
            ``MultiModalGuiderParams(...)`` call, or passes a value this helper cannot resolve.
    """
    method = getattr(pipeline, method_name)
    tree = ast.parse(textwrap.dedent(inspect.getsource(method)))
    defaults = {
        name: param.default
        for name, param in inspect.signature(method).parameters.items()
        if param.default is not inspect.Parameter.empty
    }
    calls = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == target
        and isinstance(node.value, ast.Call)
        and getattr(node.value.func, "id", None) == "MultiModalGuiderParams"
    ]
    assert len(calls) == 1, f"{pipeline.__name__}.{method_name} builds {target} inline {len(calls)} times"

    kwargs: dict[str, Any] = {}
    for keyword in calls[0].keywords:
        assert keyword.arg is not None, f"{target} is built with **kwargs; cannot be pinned"
        if isinstance(keyword.value, ast.Name):
            name = keyword.value.id
            assert name in defaults, f"{target} is built from '{name}', which has no default argument"
            kwargs[keyword.arg] = defaults[name]
        else:
            kwargs[keyword.arg] = ast.literal_eval(keyword.value)
    return MultiModalGuiderParams(**kwargs)


@pytest.mark.parametrize("target", ["video_guider_params", "audio_guider_params"])
@pytest.mark.parametrize(
    ("pipeline", "method_name", "params"),
    [
        (TI2VidTwoStagesPipeline, "generate_two_stage", LTX_2_3_PARAMS),
        (TI2VidTwoStagesHQPipeline, "generate_two_stage", LTX_2_3_HQ_PARAMS),
        (TI2VidOneStagePipeline, "generate_one_stage_dev", LTX_2_3_PARAMS),
    ],
    ids=["standard", "hq", "one-stage"],
)
def test_constant_equals_the_inline_defaults(pipeline: type, method_name: str, params: Any, target: str) -> None:
    assert getattr(params, target) == _inline_guider_params(pipeline, method_name, target)
