"""HQ two-stage pipeline — res_2s second-order sampler for Stage 1 and Stage 2.

Inherits orchestration from :class:`TI2VidTwoStagesPipeline` and overrides the
guider defaults, TeaCache calibration, and denoiser loops to use ``res_2s``.

Ported from ltx-pipelines/src/ltx_pipelines/ti2vid_two_stages_hq.py
"""

from __future__ import annotations

from collections.abc import Sequence

import mlx.core as mx
from mlx_arsenal.diffusion import TeaCacheController

from ltx_core_mlx.components.guiders import MultiModalGuiderParams
from ltx_core_mlx.model.transformer.model import X0Model
from ltx_pipelines_mlx.ti2vid_two_stages import DEFAULT_CFG_SCALE, TI2VidTwoStagesPipeline
from ltx_pipelines_mlx.utils.samplers import res2s_denoise_loop
from ltx_pipelines_mlx.utils.types import DEFAULT_AUTO_DURATION, AutoDuration

# TeaCache calibration constants for the HQ res_2s path (LTX-2 stage 1, 30
# steps, 384x576x65 reference shape, MLX bf16 q8).
LTX2_HQ_TEACACHE_COEFFICIENTS: list[float] = [
    1.2692083808655041,
    -0.033401134092491416,
]
LTX2_HQ_TEACACHE_THRESH: float = 1.0


def _build_hq_teacache_controller(num_steps: int, thresh: float | None) -> TeaCacheController:
    """Construct an HQ-specific TeaCacheController calibrated on res_2s."""
    if not LTX2_HQ_TEACACHE_COEFFICIENTS:
        raise RuntimeError(
            "TeaCache coefficients for the LTX-2 HQ path are not calibrated yet — "
            "run scripts/calibrate_teacache.py --hq to generate them, then paste "
            "the values into LTX2_HQ_TEACACHE_COEFFICIENTS in this file."
        )
    return TeaCacheController(
        num_steps=num_steps,
        rel_l1_thresh=thresh if thresh is not None else LTX2_HQ_TEACACHE_THRESH,
        coefficients=LTX2_HQ_TEACACHE_COEFFICIENTS,
    )


class TI2VidTwoStagesHQPipeline(TI2VidTwoStagesPipeline):
    """HQ two-stage generation with res_2s second-order sampler."""

    def _x0_model_cls(self):
        return X0Model

    def _make_stage1_teacache(
        self, enable_teacache: bool, stage1_steps: int, teacache_thresh: float | None
    ) -> TeaCacheController | None:
        if not enable_teacache:
            return None
        controller = _build_hq_teacache_controller(stage1_steps, teacache_thresh)
        controller.reset()
        return controller

    def _run_stage1_denoise(self, **kwargs):
        return res2s_denoise_loop(**kwargs)

    def _run_stage2_denoise(self, **kwargs):
        return res2s_denoise_loop(**kwargs)

    def _stage2_audio_frozen(self, refine_audio: bool) -> bool:
        return False

    def generate_two_stage(
        self,
        prompt: str,
        height: int = 480,
        width: int = 704,
        num_frames: int | AutoDuration = DEFAULT_AUTO_DURATION,
        *,
        frame_rate: float,
        seed: int = 42,
        stage1_steps: int = 15,
        stage2_steps: int | None = None,
        cfg_scale: float = DEFAULT_CFG_SCALE,
        stg_scale: float = 0.0,
        image: str | None = None,
        images=None,
        prompt_relay=None,
        negative_prompt: str | None = None,
        generated_keyframes: int | Sequence[int] = 0,
        video_guider_params: MultiModalGuiderParams | None = None,
        audio_guider_params: MultiModalGuiderParams | None = None,
        enable_teacache: bool = False,
        teacache_thresh: float | None = None,
        tap: callable | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Generate video using HQ two-stage pipeline with res_2s sampler."""
        if video_guider_params is None:
            video_guider_params = MultiModalGuiderParams(
                cfg_scale=cfg_scale,
                stg_scale=stg_scale,
                rescale_scale=0.45,
                modality_scale=3.0,
                stg_blocks=[],
            )
        if audio_guider_params is None:
            audio_guider_params = MultiModalGuiderParams(
                cfg_scale=7.0,
                stg_scale=stg_scale,
                rescale_scale=1.0,
                modality_scale=3.0,
                stg_blocks=[],
            )
        return super().generate_two_stage(
            prompt=prompt,
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=frame_rate,
            seed=seed,
            stage1_steps=stage1_steps,
            stage2_steps=stage2_steps,
            cfg_scale=cfg_scale,
            stg_scale=stg_scale,
            image=image,
            images=images,
            prompt_relay=prompt_relay,
            negative_prompt=negative_prompt,
            generated_keyframes=generated_keyframes,
            video_guider_params=video_guider_params,
            audio_guider_params=audio_guider_params,
            enable_teacache=enable_teacache,
            teacache_thresh=teacache_thresh,
            tap=tap,
        )
