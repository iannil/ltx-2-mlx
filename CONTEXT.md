# ltx-2-mlx — Project Blueprint（CONTEXT）

> 由 fde-architect 逆向分析生成（2026-12-10，HEAD `fb838fb`，版本 0.18.0）；2026-12-11 据实校准至 HEAD `659e8a6`。既有代码是地基；本蓝图描述它现在的样子，并标出缺口。
> 需求侧（角色、功能、状态机、约束、缺口）见 [REQUIREMENTS.md](REQUIREMENTS.md)。证据等级 O / I / G 同 REQUIREMENTS.md §0。

## 系统全景

- **项目类型**: CLI 工具 + Python 库（uv workspace monorepo，3 个包）
- **一句话描述**: LTX-2（Lightricks 的视频+音频扩散模型）在 Apple Silicon 上的纯 MLX 移植：模型库、生成管线、训练工具
- **技术栈**:
  - 语言: Python ≥3.11（`.python-version` = 3.11；CI 测 3.11 / 3.12）
  - 运行时: MLX ≥0.31.0（统一内存）、mlx-lm ≥0.31.0、mlx-arsenal ≥0.2.4
  - 权重: safetensors（MLX 布局，由 mlx-forge 预转换）、huggingface-hub
  - 媒体: ffmpeg / ffprobe（系统安装；libx264，HDR 需 libx265）、Pillow、OpenEXR（可选 `hdr` extra）
  - 训练: pydantic ≥2、PyYAML、rich、tqdm；可选 wandb / hub
  - 构建: hatchling；包管理 uv workspace
  - 质量: ruff（line-length 120）、ty（多条规则因 MLX stub 关闭）、pytest（`slow` marker）、pre-commit（便利，非门禁）
  - 发布: release-please（python release-type）+ GitHub Actions
- **架构红线**: REQUIREMENTS.md §4 的 C1–C9（Metal 内存、流式解码、只加载不转换、像素空间位置、逐 token timestep、watchdog 护栏等）

## 系统结构

依赖方向 **O**：`ltx-pipelines-mlx → ltx-core-mlx`；`ltx-trainer-mlx → ltx-core-mlx + ltx-pipelines-mlx`；根包聚合前两个。

体量 **O**（`git ls-files '*.py'` 口径，2026-12-11 @ `659e8a6`）：

| 包 | LOC | 文件 | 职责 |
|---|---:|---:|---|
| `ltx-core-mlx` | 18,133 | 90 | 模型库：DiT、VAE、音频、文本编码、加载器、条件系统 |
| `ltx-pipelines-mlx` | 19,640 | 41 | 生成管线 + CLI（入口 `ltx-2-mlx`；含 `demosaic` 两模块） |
| `ltx-trainer` | 6,059 | 15 + 4 策略 + 3 YAML | 训练工具 |
| `tests/` | 34,603 | 137 个 `test_*.py` | 测试 |

### ltx-core-mlx 子包 **O**

| 子包 | 职责 | 关键文件 |
|---|---|---|
| `model/transformer/` | DiT：模型、联合 AV block、注意力、RoPE、AdaLN、块稀疏注意力 | `model.py` 1288、`sparse_attention.py` 581、`transformer.py` 518、`rope.py` 300、`attention.py` 234 |
| `model/video_vae/` | 卷积视频 VAE + 分块混合 / 解码预算 | `video_vae.py` 955、`tiling.py` 834 |
| `model/video_vae/diffusion_decoder/` | 2.5 扩散视频解码器（邻域注意力、分块、关键帧流） | `decoder.py` 618、`tiling.py` 577、`neighborhood_attention.py` 408、`keyframes.py` 222 |
| `model/audio_vae/` | 音频 VAE、BigVGAN vocoder、BWE | `bwe.py` 405、`vocoder.py` 344、`audio_vae.py` 329 |
| `model/upsampler/` | latent 上采样（空间 ×2 / ×1.5，时间 ×2） | `model.py` 378 |
| `text_encoders/gemma/` | Gemma 3（mlx-lm）与 Gemma 4 塔、特征提取、1D connector | `gemma4.py` 643、`embeddings_connector.py` 425、`encoders/base_encoder.py` 319 |
| `loader/` | safetensors / LoRA 加载、键重映射、块流式 | `block_streaming.py` 709、`lora_adapters.py` 270、`fuse_loras.py` 245、`sd_ops.py` 170 |
| `conditioning/` | latent 状态、掩码代数、条件项、Prompt Relay | `prompt_relay.py` 368、`types/latent_cond.py` 319、`mask_utils.py` 207、`types/keyframe_slots.py` 195 |
| `components/` | 扩散步基元、guider、patchifier、模态 tiling | `modality_tiling.py` 507、`guiders.py` 297、`diffusion_steps.py` 262 |
| `guidance/` | NAG、STG 扰动配置 | `nag.py` 168、`perturbations.py` 80 |
| `duration_head/` | 从 connector 输出预测时长 | `duration_head.py` 305 |
| `color/` + `hdr.py` | HDR 色彩：原色矩阵、HLG、YUV、ACEScct | `primaries.py`、`hlg.py`、`yuv.py` |
| `utils/` | 权重加载 / 量化、位置、ffmpeg、图像、音频、内存 | `weights.py` 244、`image.py` 126、`ffmpeg.py` 113、`positions.py` 109 |

### ltx-pipelines-mlx 管线类层次 **O**

```mermaid
graph TD
    BP["BasePipeline (_base.py:149)"]
    BP --> T2["TI2VidTwoStagesPipeline (dev DiT + CFG)"]
    T2 --> T1["TI2VidOneStagePipeline"]
    T2 --> HQ["TI2VidTwoStagesHQPipeline (res_2s)"]
    T2 --> D["DistilledPipeline"]
    D --> AD["A2VidDistilledPipeline"]
    AD --> ADF["A2VidDFRPipeline"]
    D --> ED["ExtendDistilledPipeline"]
    D --> DFR["DFRPipeline"]
    T2 --> A2["A2VidPipelineTwoStage"]
    BP --> IC["ICLoraPipeline"]
    IC --> LD["LipDubPipeline"]
    BP --> RT["RetakePipeline"]
    BP --> HDR["HDRICLoraPipeline"]
```

| 类 | 变换器 | 阶段 | 采样器 | 引导 |
|---|---|---|---|---|
| `TI2VidOneStagePipeline` | dev | 1（全分辨率） | `guided_denoise_loop` | CFG + STG |
| `TI2VidTwoStagesPipeline` | dev；stage 2 前融合 distilled LoRA | 2（半 → 上采样 → 全） | `guided_denoise_loop` → `denoise_loop` | stage 1 CFG + STG |
| `TI2VidTwoStagesHQPipeline` | 同上 | 2 | `res2s_denoise_loop` 两阶段 | CFG（STG 参数见 G2） |
| `DistilledPipeline` | distilled | 2 | 2.3 确定性 / 2.5 ancestral | 无；可选 NAG |
| `DFRPipeline` | distilled + detailing LoRA | 画布 stage 1 + detailing stage 2 + 时间轮次 + 空间尾声 | `_run_denoise_loop` / ancestral | 无；NAG |
| `A2VidPipelineTwoStage` | dev | 2，音频冻结 | `guided_denoise_loop` → `denoise_loop` | 仅视频 CFG + STG |
| `A2VidDistilledPipeline` / `A2VidDFRPipeline` | distilled | 2 | 继承 | 无 |
| `ExtendDistilledPipeline` | distilled | 2 | 继承 | 无 |
| `ICLoraPipeline` | distilled（或 dev + distilled LoRA） | 1–3 | `denoise_loop` / `euler_cfg_pp_denoising_loop`（仅单阶段） | 无 |
| `LipDubPipeline` | distilled + lipdub LoRA | 2 | `denoise_loop` | 无 |
| `RetakePipeline` | dev 或 distilled | 1 | `guided_denoise_loop` / `denoise_loop` | dev：CFG + STG |
| `HDRICLoraPipeline` | distilled + HDR LoRA | 1，仅视频 | `denoise_loop` | 无 |
| `DemosaicPipeline` | 组合 `ICLoraPipeline`（视频-only + 源音频直拷） | 1（默认）或 2（`--two-stage`） | 委托 `ICLoraPipeline` | 无 |

### ltx-trainer 模块 **O**

| 文件 | 职责 |
|---|---|
| `trainer.py` 1145 | `LtxvTrainer`：循环、损失闭包、LoRA 设置、检查点、W&B |
| `config.py` 510 | pydantic `LtxTrainerConfig` + 10 个子模型（`extra="forbid"`） |
| `preprocess.py` 527 | 离线编码 `latents/`、`conditions/`、`audio_latents/` |
| `model_loader.py` 370 | 加载变换器 / 文本编码器 / 特征提取器 / VAE 编码器 |
| `validation_sampler.py` 345 | 训练中校验采样 |
| `datasets.py` 330 | `PrecomputedDataset`、`DummyDataset` |
| `slice_clips.py` 294 | ffmpeg 切片 |
| `progress.py` 238 / `config_display.py` 149 | Rich 进度与配置展示 |
| `captioning.py` 238 / `quantization.py` 91 / `gemma_8bit.py` 48 | **无人引用**（G6） |
| `training_strategies/` | `base_strategy` + `text_to_video` + `video_to_video` + 工厂 |
| `configs/` | `lora_t2v.yaml`、`lora_v2v.yaml`、`lora_av_whisper.yaml` |

## 核心数据字典

跨模块边界的类型 **O**：

| 类型 | 文件 | 关键字段 | 产生 → 消费 |
|---|---|---|---|
| `LatentState` | `conditioning/types/latent_cond.py:45` | `latent`、`clean_latent`、`denoise_mask`、`positions?`、`attention_mask?`、`keyframes_mask?`、`generated_keyframe_layout?`、`generated_keyframes?`、`frozen` | `create_initial_state` / `noise_latent_state` → 各条件项 `.apply()` → 管线与采样循环 |
| `GeneratedKeyframeLayout` | `latent_cond.py:14` | `pixel_frame_indices`、`tokens_per_keyframe`、`first_token` | `VideoGeneratedKeyframeSlots` 写 → `extract_generated_keyframes` 读 |
| `VideoConditionByLatentIndex` | `latent_cond.py:81` | `frame_indices`、`clean_latent`、`strength` | 管线 / trainer；原地替换帧 token |
| `VideoConditionByKeyframeIndex` | `types/keyframe_cond.py:86` | `frame_idx`、`keyframe_latent`、`strength`、`num_pixel_frames`、`keyframe_positions` | 管线；追加 token |
| `VideoConditionByReferenceLatent` | `types/reference_video_cond.py:14` | `reference_latent`、`reference_positions?`、`downscale_factor`、`strength` | IC-LoRA |
| `AudioConditionByReferenceLatent` | `types/reference_audio_cond.py:17` | `patchified`、`positions`、`strength` | 管线 |
| `VideoGeneratedKeyframeSlots` | `types/keyframe_slots.py:32` | `pixel_frame_indices`、`frame_rate`、`initial_keyframes?` | DFR / `--num-generated-keyframes` |
| `TemporalRegionMask` | `latent_cond.py:138` | `start_frame`、`end_frame` | retake |
| `ConditioningItemAttentionStrengthWrapper` | `types/attention_strength_wrapper.py:16` | `conditioning`、`attention_mask` | 包装任意条件项 |
| `Modality`（dataclass） | `model/transformer/modality.py:25` | `latent`、`sigma`、`timesteps`、`positions`、`context`、`enabled`、`context_mask?`、`attention_mask?`、`keyframes_mask?` | 仅 `components/modality_tiling.py` 使用 |
| `Modality`（Enum） | `model/transformer/model.py:358` | `VIDEO` / `AUDIO` | 由 `ltx_core_mlx.model` 公开导出（与上一行同名，G1） |
| `LTXModelConfig` | `model.py:364` | 24 个字段：`num_layers=48`、`video_dim=4096`、`audio_dim=2048`、`rope_type="split"`、`ff_bias`、`use_keyframes_abs_pos_embedding` 等 | `from_checkpoint_dir` 读 `embedded_config.json` / `config.json` |
| `LTXModel` / `X0Model` | `model.py:546` / `:1212` | `__call__` 21 个 kwargs（`*_latent`、`timestep`、`*_text_embeds`、`*_positions`、掩码、`perturbations`、`tap`、`block_stack_override`、`block_provider`、`video_sigma` / `audio_sigma`、`nag`） | 管线；被 `X0Model` / `TiledLTXModel` / `StreamingLTXModel` 包装 |
| `NAGConfig` / `NAGGuidance` | `guidance/nag.py:44` / `:88` | `scale=11.0`、`alpha=0.25`、`tau=2.5`、`audio=True` / 正面与负面 embedding | 管线 → `LTXModel.__call__(nag=)` |
| `MultiModalGuiderParams` / `MultiModalGuider` | `components/guiders.py:38` / `:107` | `cfg_scale`、`stg_scale`、`stg_blocks`、`rescale_scale`、`modality_scale`、`skip_step` | 管线构造 → `guided_denoise_loop` / `res2s_denoise_loop` |
| `EulerDiffusionStep` / `EulerAncestralDiffusionStep` / `Res2sDiffusionStep` / `EulerCfgPpDiffusionStep` | `components/diffusion_steps.py:54/77/128/199` | `step(sample, denoised, sigmas, step_index)`；ancestral 另有 `eta`、`s_noise` | 采样循环 |
| `BlockStreamer` / `StreamingLTXModel` | `loader/block_streaming.py:186` / `:422` | mmap 权重、逐块 `bind`、`_shared_block`、`_compiled_block`、`_lora_sources` | `--low-ram` 路径 |
| `BlockLoraSource` | `block_streaming.py:52` | `strength`、`fuse`、`block_prefix` | 流式 LoRA（detailing / IC-LoRA / HDR） |
| `AttachedLoras` | `loader/lora_adapters.py:141` | `_replaced`、`skipped`、`.detach()` | `LTX2_LORA_MODE=unfused` |
| `TilingConfig` | `model/video_vae/tiling.py:136` | `spatial_config`、`temporal_config`；`.default()` = 768 px / 64 重叠，80 帧 / 24 重叠 | VAE 编解码 |
| `DiffusionDecoderConfig` | `diffusion_decoder/config.py:22` | `in_channels=128`、`stage_channels`、`stage_depths`、`stage5_kernel=(11,11,11)` 等 | `LTX_2_5_DIFFUSION_DECODER` / safetensors 元数据 |
| `DecodeKeyframes` | `diffusion_decoder/keyframes.py:32` | `latents`、`pixel_frame_indices`、`clip_start_frame` | DFR → 关键帧感知解码 |
| `SparseAttentionState` | `model/transformer/sparse_attention.py:71` | `taus`、`sigmas`、`min_tokens=4096`、`tokens_per_frame` | `LTXModel.set_sparse_attention` |
| `PromptRelayInput` | `conditioning/prompt_relay.py:39` | `local_prompts`、`segment_lengths?`、`epsilon=1e-3`、`strength`、`audio_strength?`、`audio_epsilon?` | 管线 → cross-attention 掩码 |
| `ImageConditioningInput` | `ltx_pipelines_mlx/utils/types.py:74` | `path`、`strength`、`binding`、`crf?`、`from_end`；`.at` / `.replace` / `.guide` / `.last` | CLI `ImageAction` → 管线 |
| `AutoDuration` | `ltx_pipelines_mlx/utils/types.py:23` | `min_seconds=1.0`、`max_seconds=20.0` | `generate` 的 `-f` 默认值 |
| `StepMetrics` | `ltx_trainer_mlx/trainer.py:63` | `step`、`total_steps`、`loss`、`lr`、`step_time_s`、`peak_memory_gb?` | trainer → `metrics_callback` |

## 架构模式

| 模式 | 状态 | 说明 |
|:----|:----:|:-----|
| 门面 + 组装 | ✅ | `BasePipeline` 持有 block（prompt encoder、image conditioner、upsampler、解码器）并代理属性 |
| 模板方法 | ✅ | 父类 `generate_and_save` / `generate_two_stage` 定义生命周期；子类覆盖阶段钩子（`_stage1`、`_stage2`、`_stage1_audio_state` 等） |
| 包装器 | ✅ | `X0Model`、`TiledLTXModel`、`StreamingLTXModel` 包装 `LTXModel`，签名不变 |
| 条件项对象 | ✅ | 每个 conditioning item 实现 `.apply(state, spatial_dims)`，并可被注意力强度包装 |
| 策略 | ✅ | trainer 的 `TrainingStrategy`（t2v / v2v）；采样器的 stepper 注入 |
| 回调 / 钩子 | ✅ | `on_step`、`tap`（采样）；`step_callback`、`metrics_callback`（训练） |
| 权重流式 | ✅ | 块流式：mmap + 逐块 bind + 编译共享 block |
| 事件驱动 / 消息队列 | ❌ | 单进程同步执行 |
| 持久化 / 数据库 | ❌ | 无数据库；产物是 mp4 / EXR / safetensors / YAML |
| 多租户 / 鉴权 | ❌ | 本地 CLI 工具 |

## 部署架构

```mermaid
graph TD
    U["用户 / 下游应用"] --> CLI["ltx-2-mlx CLI (cli.py)"]
    U --> API["Python API (管线类)"]
    CLI --> P["管线 (ltx_pipelines_mlx)"]
    API --> P
    P --> C["模型库 (ltx_core_mlx)"]
    P --> HF["HuggingFace Hub (snapshot_download)"]
    P --> FS["本地 pack 目录"]
    C --> MLX["MLX 运行时 (Apple Silicon 统一内存)"]
    P --> FF["ffmpeg / ffprobe (libx264, libx265)"]
    FF --> OUT["mp4 / EXR / WebP 预览"]
    CLI --> T["ltx_trainer_mlx (train / preprocess / slice)"]
    T --> C
```

## API 契约

### CLI（14 个子命令）**O**

入口 `ltx-2-mlx = ltx_pipelines_mlx.cli:main`；解析器 `cli.py:521-1435`；分派 `cli.py:1475-1492`；`--seed -1` 解析为随机；`RuntimeError` 映射为 GPU watchdog 提示。

| 子命令 | 处理器 | help 分级标签 | 用途 |
|---|---|---|---|
| `generate` | `_cmd_generate` | 无 | T2V / I2V，五种模式 |
| `a2v` | `_cmd_a2v` | `[beta]` | 音频驱动 |
| `retake` | `_cmd_retake` | `[beta]` | 重拍时间窗 |
| `extend` | `_cmd_extend` / `_cmd_extend_distilled` | `[beta]` | 延长片段 |
| `ic-lora` | `_cmd_ic_lora` | 无 | 参考视频控制 |
| `lipdub` | `_cmd_lipdub` | `[experimental]` | 口型重对 |
| `hdr-ic-lora` | `_cmd_hdr_ic_lora` | `[experimental]` | SDR → HDR |
| `demosaic` | `_cmd_demosaic` | `[experimental]` | 流式 ROI 去马赛克（基于 IC-LoRA） |
| `add-mosaic` | `_cmd_add_mosaic` | — | 合成马赛克测试/训练对 |
| `enhance` | `_cmd_enhance` | — | Gemma 增强提示 |
| `info` | `_cmd_info` | — | pack 信息 |
| `train` | `_cmd_train` | — | YAML 训练 |
| `preprocess` | `_cmd_preprocess` | — | 训练数据编码（含 `--reference-videos`） |
| `slice` | `_cmd_slice` | — | 切片 |

共享参数组（组合，非 argparse parents）**O**：

| 组 | 适用子命令 | 内容 |
|---|---|---|
| `_add_base_args:61-110` | generate, a2v, ic-lora, retake, extend, lipdub | `-p/--prompt`（必填）、`-o/--output`（必填）、`-m/--model`（默认 `dgrauet/ltx-2.3-mlx-q8`）、`--gemma`（默认 `mlx-community/gemma-3-12b-it-4bit`）、`-s/--seed`（-1）、`-q/--quiet`、四个 `--stepwise-*` |
| `_add_generation_args:293-377` | generate, a2v, ic-lora | `-H` 480、`-W` 704、`-f`、`--frame-rate`（必填）、`--low-ram`；tiling 三个 flag 仅 generate |
| `_add_negative_prompt_arg:190` | generate, a2v, retake, extend | `--negative-prompt` |
| `_add_nag_args:210` | generate | `--nag`、`--nag-scale`、`--nag-alpha`、`--nag-tau`、`--nag-video-only` |
| `_add_teacache_args:271` | generate, a2v | `--enable-teacache`、`--teacache-thresh` |

主要拒绝规则（解析后 `SystemExit`）**O**：

- `generate`：模式 flag 最多一个、至少一个；`--enable-teacache` 需 `--two-stage` / `--two-stages-hq`；`--refine-audio` 需 `--two-stage`；`--dfr` 拒绝 `--num-generated-keyframes`、`--cfg-scale` / `--stg-scale`、无 `--nag` 的 `--negative-prompt`，以及与时间轮次 / 空间尾声同用的 `--segment` / `--tile-*`；非 DFR 拒绝 `--detailing-lora`、`--spatial-upscalings`、`--temporal-upscalings`、`--temporal-upsampler-path`；`--diffvae-tile` 需 `--video-decoder diffusion`；Prompt Relay 与 tiling 互斥（`_base.py:868-873`）。
- `a2v`：`--distilled` 与 `--dfr` 互斥，二者都拒绝 cfg / stg / 负面提示 / TeaCache。
- `retake --distilled`、`extend --distilled`：拒绝 cfg / stg / 负面提示；后者另拒 `--steps` 与 `--direction before`。
- `ic-lora`：非 euler 采样器需 `--single-stage`；euler 拒绝 `--negative-prompt`。
- `lipdub`：必须恰好一个 `--lora`。

### Python API（主要签名）**O**

```python
# ltx_pipelines_mlx
TI2VidTwoStagesPipeline.generate_two_stage(
    prompt, height=480, width=704, num_frames=DEFAULT_AUTO_DURATION, *, frame_rate,
    seed=42, stage1_steps=30, stage2_steps=None, cfg_scale=3.0, stg_scale=1.0,
    image=None, images=None, prompt_relay=None, negative_prompt=None,
    generated_keyframes=0, video_guider_params=None, audio_guider_params=None,
    enable_teacache=False, teacache_thresh=None, tap=None, refine_audio=False,
) -> (video_latent, audio_latent)

TI2VidTwoStagesPipeline.generate_and_save(
    prompt, output_path, height=480, width=704, num_frames=DEFAULT_AUTO_DURATION, *,
    frame_rate, seed=42, stage1_steps=None, stage2_steps=None, cfg_scale=3.0, stg_scale=1.0,
    image=None, images=None, video_guider_params=None, audio_guider_params=None,
    enable_teacache=False, teacache_thresh=None, prompt_relay=None, generated_keyframes=0,
    negative_prompt=None, nag=None, refine_audio=False,
) -> str

DistilledPipeline.generate_two_stage(..., nag=None, return_stage1=False,
                                     stage1: Stage1Result | None = None, **_unused_kwargs)

ICLoraPipeline.generate(
    prompt, video_conditioning, height=480, width=704, num_frames=97, *, frame_rate, seed=42,
    stage1_steps=None, stage2_steps=None, images=None, loop_still_references=False,
    conditioning_attention_strength=1.0, conditioning_attention_mask=None,
    skip_stage_2=False, single_stage=False, stage_2_ic_lora=False, upsample_only=False,
    refine_steps=None, sampler="euler", negative_prompt=None,
)

RetakePipeline.retake_from_video(prompt, video_path, start_frame, end_frame, seed=42,
    num_steps=30, cfg_scale=3.0, stg_scale=1.0, regenerate_audio=True, negative_prompt=None)

ExtendDistilledPipeline.extend_from_video(prompt, video_path, extend_frames, *, seed=42,
    stage1_steps=None, stage2_steps=None, images=None)

HDRICLoraPipeline.generate_and_save(video, output_path, *, exr_color_space=ACESCG, **generate_kwargs) -> Path

# 钩子
OnStepFn = Callable[[int, int, mx.array, float], None]
TapFn = Callable[[int, mx.array | None, mx.array, mx.array], None]

# ltx_trainer_mlx
LtxvTrainer(cfg).train(...)
step_callback: (step, total_steps, sampled_video_paths) -> None
metrics_callback: (StepMetrics) -> None
```

### 环境变量契约 **O**

| 变量 | 读取点 | 默认 | 作用 |
|---|---|---|---|
| `LTX2_DIT_EVAL_EVERY` | core `model.py:44` | `8` | 每 N 个 DiT block `mx.eval`；0 = 全惰性图 |
| `LTX2_GEMMA_EVAL_EVERY` | core `base_encoder.py:165`、`embeddings_connector.py:351` | `1` | Gemma 物化时的 eval 节奏 |
| `LTX2_GEMMA_MAX_LENGTH` | pipelines `_base.py:877`、`utils/blocks.py:231` | `1024` | Gemma 序列长度上限 |
| `LTX2_COMPUTE_DTYPE` | core `model.py:66-75`（管线 `_base.py:58-68` 调用） | 未设 = float32 | attention / FF 内部精度 |
| `LTX2_SOL_TAU` | core `sparse_attention.py:41-58` | 未设 = 稠密 | 蒸馏 stage 2 块稀疏注意力 |
| `LTX2_LORA_MODE` | core `lora_adapters.py:39-56` | `fused` | LoRA 融合 / 运行时适配器 |
| `LTX2_ADALN_DEDUPE` | core `model.py:110` | `1` | 逐 token AdaLN 行去重 |
| `LTX2_ADALN_LAZY` | core `model.py:122` | `1` | gather 延迟到 block 内 |
| `LTX2_ADALN_DEDUPE_MIN_ROWS` | core `model.py:124` | `1024` | 去重最小行数 |
| `LTX2_ADALN_DEDUPE_MAX_FRAC` | core `model.py:126` | `0.5` | 去重最大唯一行占比 |
| `LTX2_ADALN_DEDUPE_DEBUG` | core `model.py:335` | 未设 | 打印去重校验结论 |
| `LTX2_VAE_DECODE_BUDGET_GB` | core `video_vae.py:158-162` | 统一内存的一半 | conv / diffusion 解码分块预算 |
| `LTX2_VAE_DECODE_KEEP_CACHE` | core `video_vae.py:175` | 未设 | 解码期间保留 MLX 分配器缓存 |
| `LTX2_MEDIA_WRITE_OVERLAP` | core `video_vae.py:133` | `0` | 解码与写帧重叠（未文档化，G5） |
| `LTX2_DIFFVAE_MAX_TOKENS` | pipelines `utils/blocks.py:114` | `1204224` | 强制单 tile 扩散解码的 token 上限 |
| `DIFFVAE_PARITY_NPZ` | `tests/test_diffvae_parity.py:21` | 未设 | 扩散解码 parity 的 npz 路径 |

### 权重文件契约 **O**

| 文件 | 前缀 | 定义处 |
|---|---|---|
| `transformer.safetensors` / `transformer-dev*.safetensors` / `transformer-distilled*.safetensors` | `transformer.transformer_blocks.N.*` | `model.py`、`utils/weights.py:133` |
| `vae_decoder.safetensors` / `vae_encoder.safetensors`（2.3）；`vae_decoder_conv` / `vae_encoder_conv`（2.5） | `vae_decoder.` / `vae_encoder.` | `model/video_vae/video_vae.py` |
| `vae_decoder_av.safetensors`（2.5） | `vae_decoder_av.`（严格加载；配置取 `__metadata__`） | `diffusion_decoder/decoder.py:616` |
| `audio_vae.safetensors` | `audio_vae.` / `audio_vae.encoder.` | `model/audio_vae/audio_vae.py` |
| `vocoder.safetensors` | `vocoder.` | `model/audio_vae/vocoder.py` |
| `connector.safetensors` | `connector.*` | `text_encoders/gemma/feature_extractor.py` |
| `text_encoder.safetensors` + `text_encoder_config.json`（2.5） | `text_encoder.model.` | `text_encoders/gemma/gemma4.py:78,592-641` |
| `duration_head.safetensors`（2.5） | `duration_head.` | `duration_head/duration_head.py:49,285` |
| `spatial_upscaler_x2_v1_1`（2.3）/ `spatial_upscaler_x2_v1_0`（2.5）/ `spatial_upscaler_x1_5_v1_0` | 无 | `_base.py:577-598` |
| `temporal_upscaler_x2_v1_0`（2.5） | 无 | `dfr.py` |
| LoRA 文件 | `.lora_A.weight` / `.lora_B.weight`；流式 LoRA 必须用 `transformer_blocks.` 前缀 | `loader/sd_ops.py:133-159`、`block_streaming.py:59-68` |

本地观察 **O**：`models/ltx-2.5-mlx-q8/`（70 GB，未跟踪）是一套完整的 2.5 q8 pack，含上述全部 2.5 文件、`tokenizer.json`、`embedded_config.json`、`quantize_config.json`、`split_model.json` 与一个 distilled LoRA。

## 领域词汇表

| 术语 | 英文 / 代码标识 | 定义 | 边界 |
|---|---|---|---|
| 包 | pack | 一套预转换的 MLX 权重目录（2.3 或 2.5，bf16 / q8 / q4） | 不是 checkpoint 文件；本包只读它 |
| 2.3 / 2.5 | `_is_25` | 两代模型；由 `embedded_config.json` 的 `ff_bias is False` 判定 | 不是版本号；是模型代际 |
| dev 模型 | dev transformer | 需 CFG 的基础模型 | 与 distilled 相对 |
| distilled 模型 | distilled transformer | 8 步表、无 CFG 的模型 | 可由 dev + distilled LoRA 融合得到 |
| 阶段 | stage 1 / stage 2 | 半分辨率生成 → 上采样 → 全分辨率精修 | 单阶段管线没有 stage 2 |
| latent 帧 | latent frame | 时间 8× 压缩后的帧；像素帧数须为 8k+1 | 不等于像素帧 |
| token | token | patchify 后的序列元素；视频 token 数 = F×H×W | 音频 token 25/秒 |
| sigma | sigma | 噪声水平；表见 `scheduler.py` | 逐 token 时为 `sigma * denoise_mask` |
| 冻结流 | frozen | 只作条件、不去噪的模态（mask 全 0、sigma 0） | 不等于"没有音频" |
| 条件项 | conditioning item | 实现 `.apply(state, …)` 的对象（latent index / keyframe / reference / slot / region mask） | 不直接改模型 |
| 关键帧槽 | generated keyframe slot | 2.5 上追加的单像素帧 token 槽，模型自己生成内容 | 不等于 `--image` 锚点 |
| 画布 | canvas | DFR 把请求长度补齐到整段后的 stage-1 序列 | 补齐部分不进入输出文件 |
| 分块 | tiling | VAE 解码分块（`TilingConfig`）或 DiT 模态分块（`--tile-*`） | 两者是不同机制 |
| 块流式 | block streaming / `--low-ram` | 逐块从 mmap 权重 bind 到共享 block | 只管权重内存，不管激活内存 |
| 融合 / 未融合 LoRA | fused / unfused | 就地 `W + s·B@A` 再重量化 / 运行时适配器 `base(x) + (xAᵀ)Bᵀ` | 由 `LTX2_LORA_MODE` 选 |
| 引导 | CFG / STG / modality / NAG | 条件 / 无条件、扰动自注意力、跨模态隔离、文本 cross-attention 内的负面引导 | NAG 只在无 CFG 的蒸馏路径 |
| TeaCache | teacache | 跨步残差缓存加速 stage 1 | 2.5 拒绝；同种子不同样本 |
| Prompt Relay | `--segment` | 把局部提示门控到时间片 | 与 tiling 互斥 |
| DFR | `DFRPipeline` | 关键帧画布 + detailing LoRA + 时间轮次 + 空间尾声 | 仅 2.5 |
| 时间轮次 | temporal round | 时间 ×2 上采样后按关键帧缝切 tile 重去噪 | 无重叠、带钉住前缀 |
| 空间尾声 | spatial epilogue | H/2 latent 逐窗口 detailing 到全分辨率 | 窗口不混合 |
| IC-LoRA | `ICLoraPipeline` | 参考视频作为条件 token 逐帧追加 | 需要对应 LoRA |
| CRF | image CRF | 图像条件重压缩的 H.264 CRF；33（<2.4）/ 18（≥2.4） | `0` = 不重压缩 |
| 对齐 | snap | 帧数向 8k+1、尺寸向 32/64/128 取整 | 向下取整并警告 |
| 分级 | tier | Stable / Beta / Experimental，只在文档里 | 代码里只有 help 前缀 |
| 逐步预览 | stepwise preview | 采样中把潜变量解码成预览帧 / WebP | 6 个子命令支持 |
| BWE | bandwidth extension | 16 kHz → 48 kHz 的残差带宽扩展 | 属音频链末端 |

### 待统一

- **`Modality`**：两个同名类（G1）。建议 dataclass 改名（如 `TileModality`），或停止从 `ltx_core_mlx.model` 导出 Enum。
- **`AttentionStrengthWrapper`**：CLAUDE.md 架构树里的名字；代码里只有 `ConditioningItemAttentionStrengthWrapper`。
- **pack / checkpoint / model dir**：文档与代码里混用，指同一个"权重目录"。

## 前端设计方向

不适用：项目没有前端界面（CLI + Python 库）。

## 已固化的结构里程碑（现有代码作为地基）

以下均已存在并可运行（未在本机实跑，见 REQUIREMENTS.md §0 局限）**O**：

1. **模型库** — DiT、卷积视频 VAE、扩散视频解码器、音频 VAE / vocoder / BWE、上采样器、Gemma 3 / 4 文本编码、加载器与量化、条件系统、引导组件
2. **生成管线** — 13 个管线类、12 个 CLI 子命令、5 个公开采样循环、4 张 sigma 表
3. **训练工具** — 切片、离线预处理、训练循环、两个策略、三个 YAML 配置
4. **性能开关** — 块流式、模态 tiling、计算精度、块稀疏注意力、LoRA 模式、解码预算、AdaLN 去重
5. **测试与 CI** — 128 个测试文件、lint / syntax / test ×2 Python / commitlint 四个门禁
6. **发布流水线** — release-please + relock + 70 个 tag（最新 `v0.18.0`）

## 候选里程碑（提议，未授权）

由缺口推导，按依赖排序。**这些不是已批准的工作**；D1–D5 已给出推荐（REQUIREMENTS.md §6），确认后依赖即解除。

```mermaid
graph LR
    M1["M1 契约与文档校准"] --> M2["M2 测试可达性与门禁"]
    M1 --> M3["M3 trainer 收尾"]
    M1 --> M4["M4 死代码与内部依赖"]
    M1 --> M5["M5 ADR 与版本一致性"]
    M6["M6 数值偏差排查（独立）"]
    M7["M7 本机 GPU 数值偏差排查（独立，G28）"]
```

| # | 里程碑 | 覆盖缺口 | 验收重点 | 依赖 |
|:-:|---|---|---|---|
| M1 | 契约与文档校准 | G1 G2 G4 G5 G15 G16 G20 G24 | 文档与 CLI / 环境变量 / 导出名一致；`Modality` 命名不再有歧义；HQ 的 STG 默认值按 D1 落地 | D1 |
| M2 | 测试可达性与门禁 | G11 G12 G22 G23 | 2.5 pack 可被测试发现（按 D2）；core 无测试模块有覆盖；覆盖率门槛或明确不设的理由 | D2 |
| M3 | trainer 收尾 | G6 G7 G8 G9 G10 G26 | 依赖声明完整；v2v 的 `reference_latents/` 有生产路径或被标为不可用；未读配置字段被实现或删除 | D3 |
| M4 | 死代码与内部依赖 | G18 G21 G30 | 每个未用符号的状态明确（被用 / 公开或上游镜像保留并标注 / 真死代码移除，按 D6）；`LTX_2_3_*` 常量与内联默认值有测试钉住一致性；跨模块不再依赖私有函数 | D6 |
| M5 | ADR 与版本一致性 | G3 G13 G14 | `pyproject.toml` 不再引用不存在的 ADR；版本一致性有检查或被显式放弃；relock 不再用占位符邮箱 | D5 |
| M6 | 数值偏差排查 | G25 | VAE decoder 与上游 PT 的偏差要么修复、要么有带日期的已知偏差记录 | D4，可独立 |
| M7 | 本机 GPU 数值偏差排查（2026-12-10 记录） | G28 | 40 个本机失败测试（M5 Max GPU）要么定位到根因并修复，要么有带日期的环境差异记录；CI 保持绿 | D4，可独立 |

### 执行状态 / Execution Status

| 里程碑 | 状态 | 分支 | 提交 |
|---|---|---|---|
| M1 契约与文档校准 | ✅ DONE（2026-12-10） | `fde/m1-contract-calibration` | `22c91b3`..`5c920fa` |
| M2 测试可达性与门禁 | ✅ DONE（2026-12-10） | `fde/m2-test-gating` | `2e61efb`..`515f7bc` |
| M3 trainer 收尾 | ✅ DONE（2026-12-10） | `fde/m3-trainer` | `7462355`..`2fdb6f5`（+ `a7e9ed5` D6 记录） |
| M4 死代码与内部依赖 | ✅ DONE（2026-12-10） | `fde/m4-dead-code` | `7984d8a`..`1988cb3` |
| M5 ADR 与版本一致性 | ✅ DONE（2026-12-10） | `fde/m5-adr-versioning` | `9a9c836`..`be1c48f` |
| M6 数值偏差排查（G25） | ✅ DONE（2026-12-10） | `fde/m6-g25-parity` | `3d5432c`、`ddbd172`（T5 不复现，README 记 resolved；harness 修为 fp32/CPU） |
| M7 本机 GPU 数值偏差排查（G28） | ✅ DONE（2026-12-10） | 直接在 `main`（用户决定） | `tests/conftest.py` + `tests/test_sparse_attention.py`（根因：MLX NAX / `MLX_ENABLE_TF32` 默认 1；记录见 REQUIREMENTS.md 的 G28 机制记录） |

> **2026-12-10 落地方式（用户决定）**：不走 PR。`main` 已从 `fb838fb` 快进到 `b00a0fc`，蓝图与 M1–M6 的 37 个提交全部在本地 `main` 上；未推送（`origin` 为上游 `dgrauet/ltx-2-mlx`，`main` 受保护）。`fde/*` 六个分支保留为各里程碑的提交记录。M7 起直接在 `main` 上工作。

## 架构决策记录

现有：`docs/adr/0000-adopt-intendant.md`（法语，accepted，2026-04-30：采用 intendant 作为治理框架，stack=python，advisory）。

`pyproject.toml:94` 引用的 ADR-0003 原本不存在（G3）。按 D5 的推荐，先改掉那处悬空引用，再写新 ADR，避免编号撞车。

已提交并标 Accepted（2026-12-10，`ca19eb9` / M5 `9a9c836`）：

| 文件 | 决策 | 三条件 | 依据 |
|---|---|:--:|:--:|
| `docs/adr/0001-load-preconverted-weights-only.md` | 只加载预转换权重，不在本包做权重转换 | ✓✓✓ | 转换在 mlx-forge；无 torch 依赖；`validate_config_matches_weights` |
| `docs/adr/0002-block-streaming-mmap-shared-block.md` | 块流式用 mmap + 单个编译共享块，不移植上游 CUDA 流式 | ✓✓✓ | `loader/block_streaming.py`、`mx.compile(shared, inputs=shared)`、`_base.py:219` |
| `docs/adr/0003-pre-1-0-versioning.md` | `0.y` 段当 major，`0.z` 为增量 | ✓✓✓ | CHANGELOG 前言、release-please 配置、commitlint |
| `docs/adr/0004-pixel-space-positions.md` | RoPE 位置用像素空间（带因果修正）÷ fps，不用 latent 下标 | ✓✓✓ | `utils/positions.py` 的实际实现 |

未采纳：成熟度分级只放文档、不进代码——可逆，不满足"难以逆转"；理由已写在 `docs/PIPELINE_MATURITY.md` §How to read this in code。

## 测试策略

- **框架**: pytest；`testpaths = ["tests"]`；marker `slow`（权重门控）
- **规模** **O**: 128 个 `test_*.py`、32,300 LOC、约 1,600 个 `def test_`；其中约 1,400 个不需要权重 **I**
- **层级**:
  - 单元 / 契约（无权重）：多数测试
  - 权重门控：18 个文件，依赖 `tests/conftest.py` 的模块常量 `MODEL_DIR`（HF 缓存里的 2.3 q8）与 `LTX25_Q8_DIR`（硬编码 `~/Work/mlx/models/ltx-2.5-mlx-q8`）——**不是环境变量**（G11）
  - PT parity：`tests/parity_*_reference.py` 与 `tests/parity_keyframe/`，需独立 torch 环境，不在默认套件
  - 回归基线：`tests/regression/`（seed 9803402，goldens `g1_two_stage` / `g2_hq` / `g3b_hedgehog`），只有配置在 pytest 内
- **CI 门禁** **O**: `lint`（ruff check + format --check）、`syntax`（`ast.parse`）、`test`（macos-15，3.11 / 3.12，`uv run ty check` + `pytest -m "not slow"`）、`commitlint`（PR 标题）
- **文档同步守护**: `tests/test_docs_flags.py`（7 个子命令的 flag 互见）、`tests/test_cli_help.py`（分级标签与示例）
- **缺口**: G11 G12 G22 G23 G24 G25
- **纪律**（CLAUDE.md）: 测试与代码同时提交；无测试不提交

## 文档规范

| 文档 | 角色 | 维护方式 |
|---|---|---|
| `README.md` | 用户入口：安装、快速开始、CLI 参考、权重 | 手工；未覆盖 `train` / `preprocess` / `slice`（G15） |
| `CHANGELOG.md` | 用户可见变更 | release-please 生成（Keep-a-Changelog 形状） |
| `docs/PIPELINES.md` | 管线选择与 flag 矩阵 | 手工；`test_docs_flags.py` 守护 flag 同步 |
| `docs/PIPELINE_MATURITY.md` | 分级与晋升标准 | 手工；`test_cli_help.py` 守护 help 标签 |
| `CLAUDE.md` | AI 协作约定（165 KB） | 手工；与代码有多处偏差（见缺口清单） |
| `docs/adr/` | 架构决策 | 手工；0000（法语，intendant 采纳）+ 0001–0004（英语，逆向记录，2026-12-10 标 Accepted） |
| `REQUIREMENTS.md` / `CONTEXT.md` | fde 蓝图（本文件） | 逆向生成；后续由 fde-reconcile 校准 |

## 数据库迁移策略

不适用：项目无数据库。

## 部署方案

- **运行方式**: 本地运行（Apple Silicon，macOS）；`uv run ltx-2-mlx …` 或 `pip install` 后直接调用
- **部署平台**: 无服务端、无容器化
- **系统依赖**: ffmpeg / ffprobe（libx264；`hdr-ic-lora` 需 libx265），`hdr` extra 需 OpenEXR
- **模型来源**: HuggingFace `snapshot_download` 或本地 pack 目录
- **CI/CD**: GitHub Actions（见测试策略）；发布由 release-please 驱动
- **关键环境变量**: 见 §环境变量契约

## 当前进度

- **当前阶段**: M1–M7、`demosaic` / `add-mosaic`、`preprocess --reference-videos`（G8）与 G29 修复已全部在本地 `main` 落地
- **状态**: 静态检查（ruff / format / ty）全绿；非 slow 全量测试（2163 passed / 0 failed）与分支覆盖率门禁（80.39 % ≥ 75 %）通过；`DemosaicPipeline` 已在 LTX-2.5 q8 + `kiyo-ltx-v1` 真实权重（LoRA + ONNX 检测器 + 预计算 prompt embedding）上完成多窗口端到端冒烟验证
- **代码状态**: 本地 `main` 领先 `origin/main`（未推送）；工作树干净
- **下一步**: 按需运行 `scripts/eval_demosaic.py` 在真实场景视频上做质量对比评测，或整理分支推送上游
