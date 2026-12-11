# ltx-2-mlx — 逆向需求规格（REQUIREMENTS）

> 由 fde-architect 逆向分析生成（2026-12-10，HEAD `fb838fb`，版本 0.18.0）；2026-12-11 据实校准至 HEAD `659e8a6`。
> 本文件描述**代码里实际存在的需求**，不是愿望清单。配套蓝图见 [CONTEXT.md](CONTEXT.md)。

## 0. 证据等级与局限

| 标记 | 含义 |
|---|---|
| **O** | Observed：在代码中读到，附文件（必要时附行号） |
| **I** | Inferred：从命名、调用链或部分阅读推断 |
| **G** | Gap：文档与代码不一致、缺失、或无法确认 |

局限：

- 非 slow 全量测试套件与覆盖率门禁已在 `.venv`（Python 3.11.15）实跑通过；`slow` 权重门控测试与 `demosaic` 真实权重 E2E 需按需在本地权重包上单独运行
- CLAUDE.md / docs 里的部分历史耗时、PSNR、内存数字未逐项复测

## 1. 角色

| ID | 角色 | 与系统的接触面 | 证据 |
|---|---|---|---|
| R1 | CLI 用户 | `ltx-2-mlx <14 个子命令>` | O `cli.py` |
| R2 | 程序化调用方 | `ltx_pipelines_mlx` 导出 14 个管线类 + `BasePipeline` + 7 个 block | O `ltx_pipelines_mlx/__init__.py` |
| R3 | 训练用户 | `slice` → `preprocess` → `train --config YAML` | O `cli.py:1241-1305` |
| R4 | 权重供应方（外部） | MLX 格式 pack（本地目录或 HF repo id，自行准备） | O 加载契约（见 CONTEXT.md §权重文件契约） |
| R5 | 上游参考实现（外部） | Lightricks LTX-2 的 `ltx-core` / `ltx-pipelines`，移植真源 | O `tests/parity_*` |
| R6 | LoRA 供应方（外部） | Lightricks gated IC-LoRA / detailing / HDR LoRA；社区 LoRA | O `ic_lora.py`、`dfr.py`、`hdr_ic_lora.py` |
| R7 | 维护者 | 向受保护的 `main` 提 PR，conventional commits | O `commitlint.config.mjs`（`ci.yml` 已于 2026-12-11 删除） |
| R8 | 发布机器人 | release-please App + relock workflow | O `.github/workflows/release-please.yml`、`relock-on-release.yml` |

## 2. 功能清单

### 2.1 视频生成（`generate`）

| ID | 功能 | 说明 | 关键位置 | 证据 |
|---|---|---|---|---|
| F1.1 | 五种生成模式 | `--one-stage` / `--two-stage` / `--two-stages-hq` / `--distilled` / `--dfr`，必须恰好一个 | `cli.py:1395,1637` | O |
| F1.2 | 多锚点 I2V | `--image PATH [FRAME STRENGTH [BINDING] [CRF]]` 可重复；binding `auto` / `replace` / `guide`；`last` 跟随帧数 | `utils/types.py`、`utils/args.py` | O |
| F1.3 | 自动时长 | 2.5 pack 省略 `-f` 时由 DurationHead 预测，`--auto-duration MIN:MAX` 夹取；2.3 pack 在加载 Gemma 前立即报错 | `utils/blocks.py`、`utils/types.py` | O |
| F1.4 | 生成关键帧槽 | `--num-generated-keyframes N`（2.5 pack，仅 stage 1；`--dfr` 自己放置并拒绝该 flag） | `conditioning/types/keyframe_slots.py` | O |
| F1.5 | Prompt Relay | `--segment` 把局部提示门控到时间片（视频 `attn2` + 音频 `audio_attn2`） | `conditioning/prompt_relay.py` | O |
| F1.6 | 无音频输出 | `--no-audio`：跳过音频解码与混流 | `cli.py` | O |
| F1.7 | 扩散视频解码器 | `--video-decoder {conv,diffusion}`（默认 conv）、`--diffvae-tile F H W` | `model/video_vae/diffusion_decoder/` | O |
| F1.8 | 逐步预览 | `--stepwise-image-output-dir` / `-interval` / `-frames` / `-frame`（6 个共享基础参数的管线） | `cli.py:61-110`、`utils/stepwise.py` | O |

### 2.2 音频驱动（`a2v`）

| ID | 功能 | 说明 | 证据 |
|---|---|---|---|
| F2.1 | dev + CFG 两阶段 | 输入音频在两个 stage 都冻结；输出混流**源**音频 | O |
| F2.2 | `--distilled` | 无 dev 模型、无 CFG，音频同样冻结 | O |
| F2.3 | `--dfr` | DFR 画布 + detailing LoRA，音频冻结；`--distilled` 与 `--dfr` 互斥 | O `cli.py:1661-1672` |

### 2.3 重拍与延长（`retake` / `extend`）

| ID | 功能 | 说明 | 证据 |
|---|---|---|---|
| F3.1 | `retake` | 重新生成 latent 帧窗口；音频按时间区间重叠的 token 重新生成，`--no-regen-audio` 冻结 | O |
| F3.2 | `retake --distilled` | 蒸馏模型、8 步表、无 CFG、确定性 Euler | O |
| F3.3 | `extend` | 在片段后追加 latent 帧（dev + CFG） | O |
| F3.4 | `extend --distilled` | 上一窗口最后 25 像素帧钉在 index 0 的 chunk 续写；`--image` 锚定新帧 | O |

### 2.4 控制条件生成

| ID | 功能 | 说明 | 证据 |
|---|---|---|---|
| F4.1 | `ic-lora` | 参考视频条件（depth / canny / pose / motion track）；拓扑：单阶段 / 两阶段 / `--upsample-only` + `--refine-steps` / `--stage-2-ic-lora`；`--sampler {euler,euler_ancestral_cfg_pp}` | O `ic_lora.py`、`cli.py:963-1097` |
| F4.2 | `lipdub` | 参考视频 → 按源音频重对口型；输出音频是 VAE+vocoder 重建 | O `lipdub.py` |
| F4.3 | `hdr-ic-lora` | 单阶段 ACEScct SDR→HDR；HLG BT.2020 10-bit mp4 + EXR 侧车；仅 2.5 pack | O `hdr_ic_lora.py` |
| F4.4 | `demosaic` | 流式 ROI 去马赛克（`ICLoraPipeline` + 羽化合成 + 源音频直拷）；支持 grid / ONNX 检测器与固定 `--bbox` / `--mask` | O `demosaic.py`、`demosaic_utils.py` |

### 2.5 DFR（`generate --dfr`，2.5 pack）

| ID | 功能 | 说明 | 证据 |
|---|---|---|---|
| F5.1 | 关键帧画布 | 请求长度补齐到整段（24 / 32 帧候选择最小补齐），段边界放生成关键帧槽；输出裁回请求长度 | O `dfr_layout.py` |
| F5.2 | detailing stage 2 | 官方 detailing IC-LoRA（固定强度 0.5）+ 半分辨率参考 | O `dfr.py` |
| F5.3 | 时间轮次 | `--temporal-upscalings {1,2}`：时间 ×2 上采样后按关键帧缝切 tile，无重叠、带钉住前缀 | O `dfr.py:952` |
| F5.4 | 空间尾声 | `--spatial-upscalings 2`：H/4 → H/2 → 全分辨率逐窗口 detailing | O `dfr.py:1213` |
| F5.5 | 关键帧感知解码 | `--video-decoder diffusion` 时把关键帧平面作为第二流解码 | O `diffusion_decoder/keyframes.py` |

### 2.6 记忆与性能开关

| ID | 功能 | 机制 | 证据 |
|---|---|---|---|
| F6.1 | `--low-ram` 块流式 | mmap safetensors，逐块 bind 到共享 block，`mx.compile(shared, inputs=shared)`，每块 `mx.eval` | O `loader/block_streaming.py` |
| F6.2 | 模态 tiling | `--tile-frames N --tile-spatial M --tile-overlap K`（仅 `generate`），梯形权重混合 | O `components/modality_tiling.py` |
| F6.3 | 计算精度 | `LTX2_COMPUTE_DTYPE=float32\|float16\|bfloat16` | O `model/transformer/model.py:66-75` |
| F6.4 | 块稀疏注意力 | `LTX2_SOL_TAU`（仅蒸馏 stage 2 的 `attn1`，block 0 保持稠密） | O `model/transformer/sparse_attention.py` |
| F6.5 | LoRA 模式 | `LTX2_LORA_MODE=fused\|unfused` | O `loader/lora_adapters.py:39-56` |
| F6.6 | 解码预算 | `LTX2_VAE_DECODE_BUDGET_GB` 驱动 conv / diffusion 解码自动分块 | O `model/video_vae/video_vae.py:158-193` |
| F6.7 | AdaLN 去重 | `LTX2_ADALN_DEDUPE` / `_LAZY` / `_MIN_ROWS` / `_MAX_FRAC` / `_DEBUG`，启用前逐位校验 | O `model/transformer/model.py:86-355` |
| F6.8 | Watchdog 护栏 | `LTX2_DIT_EVAL_EVERY`（默认 8）、`LTX2_GEMMA_EVAL_EVERY`（默认 1） | O |

### 2.7 引导与加速

| ID | 功能 | 说明 | 证据 |
|---|---|---|---|
| F7.1 | CFG / STG / 模态隔离 | dev 路径每步最多 4 次前向；`MultiModalGuider` + `BatchedPerturbationConfig` | O `components/guiders.py`、`guidance/perturbations.py` |
| F7.2 | NAG | `--nag`：在文本 cross-attention 内用负面提示引导（仅 `--distilled` / `--dfr`） | O `guidance/nag.py` |
| F7.3 | TeaCache | `--enable-teacache` / `--teacache-thresh`（2.3 pack；2.5 拒绝） | O `ti2vid_two_stages.py`、`_base.py:366` |
| F7.4 | 采样器 | `denoise_loop`（Euler）、`euler_ancestral_denoising_loop`、`euler_cfg_pp_denoising_loop`、`res2s_denoise_loop`、`guided_denoise_loop` | O `utils/samplers.py` |

### 2.8 训练（`ltx-trainer-mlx`）

| ID | 功能 | 说明 | 证据 |
|---|---|---|---|
| F8.1 | `slice` | ffmpeg 把长视频切成规范化训练片段 | O `slice_clips.py` |
| F8.2 | `preprocess` | 离线编码 `latents/`、`conditions/`、`audio_latents/`（`--with-audio`） | O `preprocess.py:101-133` |
| F8.3 | `train` | YAML → pydantic `LtxTrainerConfig`（`extra="forbid"`）→ `LtxvTrainer`；LoRA 或全量 | O `config.py`、`trainer.py` |
| F8.4 | 训练策略 | `text_to_video`（可选音频）、`video_to_video`（参考 latent） | O `training_strategies/` |
| F8.5 | 校验采样 | 训练中按 `ValidationConfig` 生成视频 | O `validation_sampler.py` |
| F8.6 | 程序化钩子 | `step_callback(step, total, videos)`、`metrics_callback(StepMetrics)` | O `trainer.py:54-119` |

### 2.9 工具

| ID | 功能 | 说明 | 证据 |
|---|---|---|---|
| F9.1 | `enhance` | 用 Gemma 增强提示；Gemma 4（2.5 pack）抛 `NotImplementedError` | O `cli.py:2107` |
| F9.2 | `info` | 列出 pack 的 safetensors 与朴素 RAM 估算 | O `cli.py:2261` |
| F9.3 | `add-mosaic` | 对单个视频或视频目录合成像素块马赛克及掩码（用于测试与 V2V 去马赛克训练对） | O `cli.py`、`demosaic_utils.py` |

### 2.10 模型加载

| ID | 功能 | 说明 | 证据 |
|---|---|---|---|
| F10.1 | pack 识别 | `is_ltx25_pack()` ⇔ `LTXModelConfig.from_checkpoint_dir(...).ff_bias is False` | O `utils/generation.py:17` |
| F10.2 | 量化加载 | 从张量形状推导 `(bits, group_size)`；只量化带 `.scales` 的层 | O `utils/weights.py:41-182` |
| F10.3 | LoRA 键重映射 | ComfyUI / diffusers → MLX 键（`LTXV_LORA_COMFY_RENAMING_MAP`） | O `loader/sd_ops.py:133-159` |
| F10.4 | 文本编码器选择 | `select_text_encoder()` → `"gemma3"` / `"gemma4"` | O `encoders/encoder_configurator.py:79` |

### 2.11 发布

| ID | 功能 | 说明 | 证据 |
|---|---|---|---|
| F11.1 | release-please | conventional commit → 版本 bump（四个 pyproject）+ CHANGELOG + tag + GitHub Release | O `release-please-config.json`、`.release-please-manifest.json` |
| F11.2 | relock | 发布 PR 上重跑 `uv lock` 并提交 | O `relock-on-release.yml` |

## 3. 状态机

### SM1 生成生命周期

以 `TI2VidTwoStagesPipeline.generate_and_save` → `generate_two_stage` 为例（`ti2vid_two_stages.py:332-776`）；其他管线是它的子集或变体（单阶段、DFR 多轮、retake 单阶段等）。**O**

| # | 状态 | 动作 | 退出时释放 |
|:-:|---|---|---|
| S0 | 参数守卫 | 帧数来源、关键帧槽支持、TeaCache 支持检查 | — |
| S1 | 文本编码 | 加载 Gemma → 物化每个提示的 embedding → 释放 | Gemma |
| S2 | 时长解析 | 2.5 pack 上 DurationHead 预测并对齐 8k+1 网格 | — |
| S3 | 加载 | dev DiT + VAE encoder + upsampler | — |
| S4 | Stage 1 | 半分辨率、`guided_denoise_loop`（CFG/STG） | — |
| S5 | 切换 | 融合 distilled LoRA；`--low-ram` 强度 1.0 时换成预融合 streamer | — |
| S6 | 上采样 | denormalize → `LatentUpsampler` → re-normalize | — |
| S7 | 释放 | — | VAE encoder、upsampler |
| S8 | Stage 2 | 全分辨率、`denoise_loop`；音频默认冻结，`--refine-audio` 时重噪 | — |
| S9 | 释放 | — | DiT、prompt encoder |
| S10 | 解码 | 加载解码器，逐帧流式写入 ffmpeg | — |
| S11 | 收尾 | — | VAE decoder、audio decoder、vocoder |

终态：mp4（HDR 管线另写 EXR 目录）。失败：`RuntimeError` 被映射为 GPU watchdog 提示（`cli.py:1341-1351`）。

### SM2 pack 分派（2.3 / 2.5）

`_is_25` 在管线构造时解析一次，切换以下行为 **O**：

| 方面 | 2.3 | 2.5 |
|---|---|---|
| distilled LoRA 默认文件名 | 2.3 文件名 | 2.5 文件名 |
| 上采样器 | `spatial_upscaler_x2_v1_1` 优先 | `spatial_upscaler_x2_v1_0` 优先 |
| TeaCache | 可用 | 拒绝 |
| 蒸馏采样器 | 两阶段确定性 Euler | 两阶段 ancestral Euler |
| sigma 表 | `DISTILLED_SIGMAS` / `STAGE_2_SIGMAS` | `LTX_2_5_*`（**数值与 2.3 完全相同**，见 G19） |
| `hdr-ic-lora` | 构造时拒绝 | 可用 |
| `retake --distilled` | 确定性 | 确定性（不跟随 ancestral） |

### SM3 成熟度分级

分级**只存在于文档** `docs/PIPELINE_MATURITY.md`；代码里只有 5 个子命令的 help 前缀 `[beta]` / `[experimental]`（`a2v`、`retake`、`extend`、`lipdub`、`hdr-ic-lora`）。**O**

| 迁移 | 条件 |
|---|---|
| Experimental → Beta | ≥3 个不同场景（含 ≥4 s 输出）跑通；无移植层回归；LoRA ≥1.0 或局限已文档化且可接受 |
| Beta → Stable | 下游消费者使用 ≥1 个发布周期且无质量投诉；已知局限已解决或正式划出范围 |

### SM4 训练循环

| # | 阶段 | 实现 |
|:-:|---|---|
| T0 | 离线预处理 | `preprocess.py`（不在循环内） |
| T1 | 数据加载 | `PrecomputedDataset` + `_simple_dataloader`（**丢弃最后不满批**，见 G26） |
| T2 | 条件投影 | 循环内只用 feature extractor 投影 Gemma 状态；校验提示 embedding 在构造时缓存 |
| T3 | 前向 + 损失 | `_build_loss_fn` → `strategy.compute_loss`，`nn.value_and_grad` |
| T4 | 更新 | 梯度裁剪 → AdamW `update` → LR schedule |
| T5 | 指标 | `metrics_callback(StepMetrics)`（异常被吞并禁用） |
| T6 | 校验采样 | `_sample_videos` |
| T7 | 检查点 | `_save_checkpoint` + 清理；结束时无条件保存 |
| T8 | 步回调 | `step_callback(step, total, videos)`（异常向上传播） |

### SM5 发布

合并特性 PR → release-please 开/更新发布 PR → relock workflow 重同步 `uv.lock` → 合并发布 PR → tag `vX.Y.Z` + GitHub Release。**O**（`.github/workflows/`）

## 4. 约束与不可妥协项

| # | 约束 | 证据 |
|:-:|---|---|
| C1 | Metal 内存：阶段之间必须 `aggressive_cleanup()`（gc + `mx.clear_cache`） | O `utils/memory.py`；管线包 18 处导入 |
| C2 | VAE 解码必须逐帧流式写入 ffmpeg，不在 RAM 里堆全部帧 | O `video_vae.py` 的 `decode_and_stream` |
| C3 | 移植真源是上游 `ltx-core`，不是其他 MLX 移植 | I（CLAUDE.md 规则；代码中无法直接验证） |
| C4 | 本包只加载权重，不做权重转换（转换在 mlx-forge） | O（无转换代码） |
| C5 | 位置用像素空间坐标（带因果修正）÷ fps，不用 latent 下标 | O `utils/positions.py` |
| C6 | 条件化时用逐 token timestep `sigma * denoise_mask` | O |
| C7 | 插入 `mx.eval` 护栏避免 macOS GPU watchdog | O（`LTX2_DIT_EVAL_EVERY` 等） |
| C8 | 可选特性默认关闭，开启前的输出与旧版字节一致 | I（设计意图；CLAUDE.md 多处声明，未复测） |
| C9 | `main` 受保护；PR 标题用 conventional commits | O `commitlint.config.mjs`（`ci.yml` 已于 2026-12-11 删除） |

## 5. 缺口清单

| ID | 缺口 | 位置 | 影响 | 复核 |
|---|---|---|---|---|
| G1 | `Modality` 有两个同名类：tiling 用的 dataclass 与公开导出的 Enum | `model/transformer/modality.py:25` vs `model/transformer/model.py:358` | `from ltx_core_mlx.model import Modality` 拿到 Enum，容易误用 | **已修复**（M1 `86474ba`：`model/transformer/model.py` 的 `Modality` Enum 删除（`refactor(core)!:`，破坏性），与 tiling 用的 `Modality` dataclass 不再同名；`model/__init__.py` 与 `model/transformer/__init__.py` 的导出同步） |
| G2 | `--two-stages-hq` 的 STG 默认值：文档说 0.0，代码路径给 1.0 | 父类 `generate_and_save(stg_scale=1.0)` 无条件转发；HQ 不覆盖；CLI 仅在显式传参时设置 | 不传 `--stg-scale` 时 HQ 多跑一遍 STG 前向（更慢）；与 CLAUDE.md 矛盾 | **已修复**（M1 `22c91b3`：`generate_and_save` 的 `stg_scale` 改为 `float \| None = None`，只在显式传值时转发（与 `stage1_steps` 同写法），HQ 的 0.0 默认生效；`fix(pipelines)!:` 破坏性） |
| G3 | `pyproject.toml:94` 引用 ADR-0003，文件不存在；`docs/adr/` 只有法语的 0000 | `pyproject.toml`、`docs/adr/` | 类型检查严格模式的理由无处可查 | **已解决**（M5 `9a9c836`：注释改指 ADR-0000（intendant 采纳）并就地写明严格模式保持 opt-in 的实际理由；ADR 0001–0004（架构师阶段已提交 `ca19eb9`）状态标 Accepted (2026-12-10)，0000 不动，未凭空造第五个 ADR） |
| G4 | `LTX2_GEMMA_MAX_LENGTH` 的读取点在管线包，不在 core | `_base.py:877`、`utils/blocks.py:231` | 按包找环境变量会漏 | **已解决**（M1 `5838f86`：CLAUDE.md 增 `LTX2_GEMMA_MAX_LENGTH` 专节，写明读取点在管线包而非 core） |
| G5 | `LTX2_MEDIA_WRITE_OVERLAP` 在 CLAUDE.md 与 docs/PIPELINES.md 中都没有 | `video_vae.py:133` | 未文档化的行为开关 | **已解决**（M1 `5838f86`：CLAUDE.md 增 `LTX2_MEDIA_WRITE_OVERLAP` 专节） |
| G6 | trainer 三个模块无人引用：`captioning.py`、`quantization.py`、`gemma_8bit.py` | `packages/ltx-trainer/src/ltx_trainer_mlx/` | CLAUDE.md 的架构树把它们列为在用模块 | **已修复**（M3 `7462355`：三模块删除（breaking，`refactor(trainer)!:`），CLAUDE.md 训练器目录树同步） |
| G7 | trainer 导入 `mlx_lm.tuner.lora` 但未声明 `mlx-lm` 依赖 | `trainer.py:638` vs `packages/ltx-trainer/pyproject.toml` | 靠 core 的传递依赖，core 换依赖会断 | **已修复**（M3 `1cf0283`：trainer 声明 `mlx-lm>=0.31.0`，uv.lock 仅 +2 行） |
| G8 | v2v 策略读 `reference_latents/`，没有任何工具产出它 | `training_strategies/video_to_video.py:83` vs `preprocess.py` | `lora_v2v.yaml` 的手动预编码步骤无工具支撑 | **已修复**（`preprocess --reference-videos` 已实现产出 `reference_latents/`；`config.py` `ReferenceLatentsUnavailableError` 提示、`lora_v2v.yaml`、README、`test_trainer_v2v_guard.py` 已同步） |
| G9 | trainer 的两个程序化回调从 CLI 不可达 | `_cmd_train` 只调 `trainer.train(disable_progress_bars=...)` | 回调只能通过 Python API 用 | **已解决**（M3 `2fdb6f5`：按原状定位——确认为设计事实而非缺陷；CLAUDE.md 记录两者为 Python-API 专属（arity、异常语义、`metrics_callback` 失败降级）） |
| G10 | trainer 配置字段从未被读取：`checkpoints.precision`、`validation.videos_per_prompt`、`data.num_dataloader_workers`、`lora.dropout`；`get_checkpoint_metadata` 从未被调用 | `config.py`、`trainer.py` | 配置写了不生效 | **已修复**（M3 `9438620`，breaking `fix(trainer)!:`：`precision` 实现（默认 `auto` 精确复现旧行为；写入改用 `mx.save_safetensors`，numpy 无法表示 bf16）并接入 `get_checkpoint_metadata`（JSON 编码进 safetensors header）；`videos_per_prompt` 实现（`seed + n` 渲染 N 次）；`lora.dropout` 透传给 `LoRALinear`；`num_dataloader_workers` 删除（MLX 无 worker DataLoader，诚实移除优于假实现）。新增 `tests/test_trainer_config_fields.py`） |
| G11 | 权重门控测试的 2.5 pack 路径硬编码 `~/Work/mlx/models`，无环境变量覆盖 | `tests/conftest.py` | 本仓库 `models/ltx-2.5-mlx-q8/`（70 GB，完整）不会被发现 | **已修复**（M2 `2e61efb`：`LTX25_Q8_DIR` 环境变量 → `<repo>/models/ltx-2.5-mlx-q8` → `~/Work/mlx/models/…`；启用后 10 个门控文件从"整体静默跳过"变为真实执行，+60 通过） |
| G12 | 当前 `.venv` 未安装 pytest | `.venv` | 本机此刻跑不了测试套件 | **已解决**（M2 `515f7bc`：`uv sync --all-extras` 即得 dev 工具链，已写入 README "Development"） |
| G13 | `scripts/validate_versions.py` 无强制点（只有 `tests/test_release_scripts.py` 调用）；`scripts/mlx_upgrade_report.py` 无人调用 | `scripts/`、`.github/workflows/` | 版本一致性无 CI 检查 | **已解决**（M5 `1b7bc38` + `8b2f94b`：ci.yml 新增 `validate-versions` job（tag `v*` 触发 + `workflow_dispatch` 可从既有标签手动触发，跑四 pyproject 一致性校验）；`59c4b04`：`mlx_upgrade_report.py` 非死代码（环境指纹工具，按需运行），README Development 增"Judging an mlx upgrade"小节）；`ci.yml` 现已删除，该 job 不再运行 |
| G14 | relock workflow 提交了占位符邮箱 `release@users.noreply.github.com` | `.github/workflows/relock-on-release.yml:57` | 发布 PR 的提交作者邮箱是占位符 | **已修复**（M5 `60ae0c9` + `be1c48f`：作者改用已门控的 Bot PR 事件字段——`user.login` / `user.id` 经 `env:` 路由（与 commitlint 的 `PR_TITLE` 惯例一致），邮箱为 GitHub App 归属格式 `{id}+{login}@users.noreply.github.com`；不再依赖任何新 secret） |
| G15 | README 未文档化 `train` / `preprocess` / `slice` 及三个 trainer YAML | `README.md` | 训练入口对读者不可见 | **已解决**（M1 `5838f86`：README 补 `train` / `preprocess` / `slice` 三个训练入口与 trainer YAML） |
| G16 | CLAUDE.md 未提及的 flag：`--sampler`、`--loop-still-references`、`--reference-video`、`--reference-strength`、四个 `--stepwise-*`、全部 `slice` flag；docs/PIPELINES.md 未覆盖 `slice` / `preprocess` / `train` / `enhance` / `info` | `cli.py` vs 文档 | 文档与 CLI 契约有差（`test_docs_flags.py` 只覆盖 7 个子命令） | **已解决**（M1 `5838f86` + `0408f03`：CLAUDE.md 补 `--sampler` / `--loop-still-references` / `--reference-video` / `--reference-strength` / 四个 `--stepwise-*` / 全部 `slice` flag；docs/PIPELINES.md 覆盖 `slice` / `preprocess` / `train` / `enhance` / `info`） |
| G17 | `NotImplementedError` 四处：仅视频训练、空间+时间联合上采样、蒸馏管线的 `RetakePipeline.extend`、`enhance` on Gemma 4 | `model.py:1039`、`upsampler/model.py:270`、`retake.py:657`、`cli.py:2107` | 明确的未实现边界（后两处有替代路径） | 已复核 |
| G18 | 管线包中定义并导出但从未被调用的符号：`ModalitySpec`、`Denoiser`、`VideoUpsampler`、`post_process_latent`、`to_vae_range` / `from_vae_range`、`get_sigma_schedule` / `sigma_to_timestep`；`utils/constants.py` 的 guidance 参数常量未被使用（管线内联 `MultiModalGuiderParams`） | `utils/types.py`、`utils/blocks.py`、`utils/helpers.py`、`utils/media_io.py`、`scheduler.py`、`utils/constants.py` | 死代码 / 上游对齐用的镜像 | **已解决**（M4 `fb001a8` + `f536504`/`1988cb3`：按 D6（用户决定）全部保留并标注"upstream-parity mirror, kept intentionally"，逐个 grep 复核确无生产调用方；`LTX_2_3_PARAMS`/`HQ` 另有 `tests/test_guidance_params_constants.py` 把常量钉到两个 two-stage 管线与 one-stage 的内联 `MultiModalGuiderParams` 默认值（AST 读管线源码重建比对）） |
| G19 | 2.5 的 sigma 表与 2.3 数值完全相同 | `scheduler.py:51-93` | 2.5 分派改变的是采样器，不是 sigma | 已复核 |
| G20 | 陈旧注释 / 文档字符串：`stage1_steps` 文档写"default: 20"实际 30；`BasePipeline` 文档说没有生成方法但有 `load()`；core 的 `diffusion_steps.py` 引用不存在的 `utils/samplers.py`；`video_vae.py:22` 指向不存在的模块；`gemma/__init__` 文档只说 Gemma 3；根 `pyproject.toml` 注释说 trainer 依赖 HF/transformers/datasets（实际没有） | 多处 | 误导读者 | **已解决**（M1 `0408f03`：`stage1_steps` 文档默认值、`BasePipeline` 文档、core `diffusion_steps.py` 与 `video_vae.py` 的模块引用、`gemma/__init__` 的 Gemma 3/4 说明、根 `pyproject.toml` 的 trainer 依赖注释，逐条核实并改正） |
| G21 | `block_streaming.py` 导入 `lora_adapters` 的私有函数 `_in_out_features` / `_resolve` | `loader/block_streaming.py:375,518` | 跨模块依赖内部 API | **已修复**（M4 `7984d8a`：提升为公共 `linear_in_out_features` / `resolve_module_path`（带 docstring），`block_streaming.py` 两处导入、4 个调用点与 `tests/test_unfused_lora_streaming.py` 同步更新，无私有名残留） |
| G22 | core 中无测试导入的模块：`utils/diffusion.py`、`model/audio_vae/processor.py` | `ltx_core_mlx` | 无直接测试覆盖 | **已修复**（M2 `bd1c0b3`：两个模块各一组无权重单测，mel 链路对独立 NumPy 参考实现比对） |
| G23 | 覆盖率配置无 `fail_under`，CI 不传 `--cov` | `pyproject.toml`、`.github/workflows/ci.yml` | 覆盖率不设门槛 | **已修复**（M2 `7cd136a`：`fail_under = 75`，CI 的 test job 单次 pytest 调用带 `--cov`（3.11/3.12 双版本同时生效）；实测无 pack 形态 79.42 %，留 4.4 点余量作棘轮）；`ci.yml` 现已删除，覆盖率门槛仅在本地带 `--cov` 运行时生效 |
| G24 | CLI 的默认值、必填项、拒绝矩阵无测试；`test_cli_help.py` 只检查分级标签与示例，`test_docs_flags.py` 只检查 7 个子命令的 flag 是否互见于文档 | `tests/` | CLI 契约的回归靠人工 | **已修复**（M1 `5c920fa`：新增 `tests/test_cli_contract.py`（70 条 parser 级断言）钉住默认值、必填项与拒绝矩阵） |
| G25 | 关键帧路径的 PT 对照：VAE decoder 前向与上游**不一致**（max 0.97，57% rel），2026-05-06 调查记录；默认测试套件不跟踪它，当前状态未知 | （parity_keyframe 已于 2026-12-11 移除） | 可能是已知未修的数值偏差 | **已解决**（M6 `3d5432c` + `ddbd172`：当前 HEAD 重跑 T5 **不复现**——fp32/CPU max_abs 1.72e-5（rel 0.001%），逐帧平坦；根因 `6c38f1e`（2026-05-06，`spatial_padding_mode` reflect→zeros）当日已修，只是判决表从未更新；README 记带日期的 resolved 段（环境、四行 dtype/设备对照表、上游 drift 说明）；T5 脚本同步改为双侧 fp32 + 默认 CPU（`LTX_T5_DEVICE=gpu` 可注释 GPU 行），实测 CPU OK / GPU 6.0e-3 = G28 内核噪声） |
| G26 | `_simple_dataloader` 丢弃最后不满批 | `trainer.py:1120-1121` | `batch_size > 1` 且数据集大小为奇数时静默丢样本 | **已修复**（M3 `96032da`：`drop_last: bool = False`，余量批默认保留） |
| G27 | `main` 领先于最近发布：CHANGELOG 最新 0.18.0（2026-10-22），`main` 有到 2026-12-03 的提交 | `git log`（CHANGELOG.md 已移除） | 未发布的工作已在 `main` 上（观察，非缺陷） | 已复核 |
| G28 | 本机 GPU 测试基线红：40 个非 slow 测试在 Apple M5 Max（applegpu_g17s，Darwin 27，MLX 0.32.2）上失败，同一 commit `fb838fb` 的 GitHub CI（macos-15）为绿；强制 CPU 默认设备后其中 29 个通过（`test_sparse_attention.py` 的 11 个需 Metal 内核，CPU/GPU 均失败属预期）。`na3d` 探针：GPU 对参考 maxdiff 6.28e-3 vs CPU 4.77e-07。分布：`test_sparse_attention.py`(16)、`test_diffvae_na.py`(16)、`test_unfused_lora.py`(3)、`test_diffvae_blocks.py`(2)、`test_diffvae_chunked.py` / `test_diffvae_decoder.py` / `test_diffvae_layers.py` / `test_block_streaming.py`（各 1）。M2 启用 2.5 pack 后另发现两条同类：`test_duration_head.py::test_duration_head_pinned_regression`（slow，GPU 上 4.088955 vs 4.090651，rel 4.1e-4；CPU 上三值复现到 ~2e-7）、`test_diffvae_decoder.py::test_origin_tile_matches_untiled_on_its_exclusive_region`（仅独立运行时失败：新增的 slow pack 载入用例打乱未播种的 `mx.random` 流；单独跑通过，整文件在 CPU 上 24 通过）。有效基线：非 slow 40 条，含 slow 41 条 | `tests/`，本机环境 | 环境相关（M5 Max GPU 内核数值差异），非本轮改动引入；里程碑验收门槛为"相对基线无新增失败" | **已解决**（M7，2026-12-10 记录）：根因是 MLX 的 NAX 路径，与本仓库代码无关；40 条全部恢复通过，无新增失败 |
| G29 | `AudioProcessor.waveform_to_mel` 对短于 `n_fft//2 + 1` 的波形返回负帧数 → 空 mel（`(B, 0, n_mels)`）而不报错；torchaudio 同场景抛异常 | `model/audio_vae/processor.py` | 极短音频静默产出空张量，下游形状错误难定位 | **已修复**（`processor.py` 对 `T <= n_fft // 2` 抛 `ValueError`，`tests/test_audio_processor.py` 补单测） |
| G30 | `ltx_core_mlx.utils.diffusion.to_denoised` 仓库内无调用方（仅 `components/diffusion_steps.py::EulerDiffusionStep` 用 `to_velocity`） | `utils/diffusion.py` | 上游对齐用的镜像符号，属 M4 死代码范围 | **已解决**（M4 `fb001a8`：按 D6 保留并标注 upstream-parity mirror；无权重单测已由 M2 `bd1c0b3` 覆盖） |

**G28 机制记录（2026-12-10，M7）**

- **机制**：MLX 0.32.2 在 Apple GPU 17 代及以上（M5，macOS 26.2+）启用 NAX（Apple 矩阵 / 张量核）内核。`mlx/backend/metal/matmul.cpp` 中 `use_nax = metal::is_nax_available() && (env::enable_tf32() || a.dtype() != float32)`，而 `MLX_ENABLE_TF32` 的**文档默认值为 1** → float32 矩阵乘在 M5 上按 TF32 精度执行。`is_nax_available()` 要求 `gen >= 17`（`p` 家族 18）且 macOS ≥ 26.2；CI 的 macos-15 runner（GPU 代数 < 17）与 CPU 后端都没有 NAX，float32 保持精确——因此同一 commit 在 CI 绿、本机红。
- **实测**（M5 Max / MLX 0.32.2，float32 输入对 float64 参考）：256×256 GEMM max abs 5.9e-2（默认）→ **2.4e-5**（`MLX_ENABLE_TF32=0`；CPU 为 4.4e-5）；误差随 K 增长（K=8 4.0e-3 → K=1024 1.6e-1），M=1 的 GEMV 路径不受影响（2.6e-5）；逐元素乘加 / exp 精确。SDPA 同理：float32 1×32×128×128 GPU 2.8e-3 vs CPU 8.4e-7。
- **修复**：`tests/conftest.py` 在任何测试模块导入 `mlx` 之前 `os.environ.setdefault("MLX_ENABLE_TF32", "0")`（MLX 在 import 时读一次）。测试会话因此与 CI 数值完全一致——CI 本来就是全 fp32，**没有放松任何断言**——33/40 恢复通过。
- **剩余 7 条 `test_sparse_attention.py`**：NAX 硬件上 MLX 的 dense attention 对 fp16/bf16 **恒**走 `steel_attention_nax`（与 TF32 无关），与我们自建的 steel 稀疏内核不是同一内核，差 1–2 ULP（相对 L2：fp16 4.4e-4~5.0e-4、bf16 1.2e-3~1.4e-3；稀疏内核对 float32 参考反而更准）。断言改为"非 NAX 硬件逐位相等，NAX 硬件用该文件既有的容差"，CI 仍走逐位相等分支。
- **渲染影响**：默认 TF32 下 float32 矩阵乘约 1e-3 相对误差，低于 q8 / bf16 权重自身的量化噪声，也优于上游 torch 的 bf16 计算；M6 T5 解码 GPU max_abs 6.0e-3（rel 0.36%）≈ 8 bit 像素的 1 LSB（1/255 = 0.39%），肉眼不可见。代价：`MLX_ENABLE_TF32=0` 让 float32 GEMM 慢约 3×（4992×4096×4096：33 → 14.6 TFLOPS；17856×4096×16384：41.5 → 13.4），所以库本身**不改默认值**，只在测试会话里钉住；需要跨 GPU 代数可复现渲染的用户自行 `export MLX_ENABLE_TF32=0`。
- **门禁**：`uv run pytest tests/ -q -m "not slow"` → **2132 passed / 0 failed**（原 40 条全部通过，无新增失败）；受影响文件在 CPU 默认设备下 167 passed / 11 failed，11 条是需 Metal 内核的 sparse-attention 用例（预期）。

## 6. 决定记录（按最佳实践推荐，待确认）

用户已授权"全部按最佳实践推荐"。以下是推荐决定与理由；确认后 M1–M6 的前置依赖即解除。

### D1 — G2：HQ 的 STG 默认值 → **改代码**

把父类 `generate_and_save` 的 `stg_scale` 改成 `float | None = None`，只在显式传值时转发——与同一方法里 `stage1_steps` 已有的写法一致。HQ 的 `generate_two_stage` 默认 0.0 由此生效。

- **理由**：三处独立证据指向 0.0 是意图——HQ 子类签名默认 0.0、CLI help 写"default: 1.0 standard, 0.0 HQ"、CLAUDE.md 与上游 HQ 参数都是 0.0；父类文档字符串已经为 `stage1_steps` 说明了"默认 None，让子类用自己的默认值"，`stg_scale` 只是漏了同样的处理；移植真源是上游（约束 C3）。
- **影响**：只有 HQ 改变（不传 `--stg-scale` 时少一遍 STG 前向，结果与耗时都变）；`--two-stage` 仍由自身签名给 1.0；重写了 `generate_and_save` 的 7 个子类不受影响。按 ADR-0003 属"默认值变更" → `y` bump，提交需标 `!`。需补一个无权重测试：CLI 不传 `--stg-scale` 时 HQ 收到 0.0（G24 的一部分）。
- **备选**：改文档说默认 1.0——与上游 HQ 参数和 CLI help 都冲突，不推荐。

### D2 — G11：2.5 pack 的测试发现 → **加环境变量覆盖**

在 `tests/conftest.py` 增加环境变量 `LTX25_Q8_DIR`（与常量同名），优先于硬编码的 `~/Work/mlx/models/ltx-2.5-mlx-q8`；硬编码保留为回退。

- **理由**：测试不应依赖某个开发者家目录的布局；显式环境变量可移植、CI 里也能设。不把仓库内 `models/` 加进候选，避免测试隐式依赖未跟踪目录。
- **影响**：本机跑权重门控测试需 `LTX25_Q8_DIR=$PWD/models/ltx-2.5-mlx-q8`；CI 行为不变（无 pack 时跳过）。同一改动可顺带给 2.3 的 `MODEL_DIR` 加覆盖，非必需。
- **备选**：本机建软链——每台机器手工处理，且把问题藏起来。
- **实施（M2 `2e61efb`，与原决定有偏差）**：实现的候选顺序为 `LTX25_Q8_DIR` → `<repo>/models/ltx-2.5-mlx-q8` → `~/Work/mlx/models/ltx-2.5-mlx-q8`，即**额外纳入了仓库内 `models/`**。理由：原决定的前提（pack 在家目录）在本机不成立——`~/Work/mlx/models/ltx-2.5-mlx-q8` 不存在，pack 实际在仓库内 `models/`；不纳入它，10 个门控测试文件会继续整体静默跳过，"测试可达性"这一里程碑目标就落空。偏差的代价是测试行为隐式依赖一个未跟踪目录（仅当该目录存在且含 `embedded_config.json` 时才命中，且环境变量优先级更高），已在 README "Development" 中写明。

### D3 — G6：trainer 三个无人引用的模块 → **删除**

在同一个 `y` bump 里删除 `captioning.py`、`quantization.py`、`gemma_8bit.py`，提交信息点名（可从 git 恢复），并更新 CLAUDE.md 的架构树。

- **理由**：`captioning.py` 的 Qwen 路径需要 PyTorch/transformers（与"纯 MLX"相悖），Gemini 路径需要未声明的 `google-generativeai` 与 API key，且从未接入 CLI；`quantization.py` 的能力真实但配置 schema 里没有对应字段，YAML 用户够不到，要留就得做成配置驱动的功能并补测试；`gemma_8bit.py` 是 48 行的 API 兼容垫片，文档自己就说 MLX 下直接用 mlx-lm 加载即可。仓库规则是"测试与代码同提交"，三者都没有测试。
- **影响**：对直接 import 这三个模块的下游是破坏性变更（`y` bump）。若其中某个本该是承诺过的功能，正确做法是作为功能立项（进 M3 的需求），而不是留死代码。
- **备选**：保留并在 CLAUDE.md 标注"独立工具，未接入 CLI"——死代码继续无测试。

### D4 — G25：VAE decoder 与上游的偏差 → **限时复核，再决定修不修**

列为独立里程碑 M6，第一步是"在当前 HEAD 上重跑 T5 parity"。

- **理由**：57% 的相对偏差远超精度噪声；README 把它定位为 "keyframe hold-cut-decay 回归" 的根因，即有用户可见的质量影响；Stable 分级承诺 "bit-exact via regression cohort"，一个未解释的解码器偏差与该承诺冲突；调查日期（2026-05-06）早于本仓库最早提交（2026-10-07），无法从 git 判断之后是否修过——先确认现状比直接下结论便宜。
- **影响**：需要上游 PT 环境（独立 torch venv + 上游 LTX-2 指定提交）与权重，这是搭建成本；排查本身限时。结论两种：复现 → 修；不复现 → README 记一条带日期的"已解决"。
- **备选**：直接记为已知偏差——在没确认现状前等于放弃排查。

### D5 — **写四个 ADR，跳过第五个**

新增 `docs/adr/0001`–`0004`（已随蓝图提交 `ca19eb9`）；分级只放文档那条跳过。M5 已把 `pyproject.toml` 的注释改指 ADR-0000，消除与新编号的撞号。

- **理由**：前四条同时满足"难以逆转 / 缺上下文会惊讶 / 真实权衡"；分级那条可逆，不满足第一条。不凭空补 ADR-0003（原始理由无从得知），改为就地说明或删掉引用。
- **影响**：新增四个短文件；`docs/adr/` 现有 0000 是法语，新文件用英语（与仓库其余文档一致）。


### D6 — G18/G30：未用的上游镜像符号 → **保留并标注，不删除**（用户 2026-12-10 决定）

M4 原定验收"导出符号要么被用、要么被移除"作废，改为**每个符号的状态必须明确**。核实后的分类：

| 符号 | 位置 | 状态 | 处置 |
|---|---|---|---|
| `VideoUpsampler` | 管线包根 `__all__` | 公开 API，包文档写明 mirror upstream `utils/blocks.py`；仓库内未调用 | 保留 + 标注 |
| `ModalitySpec` / `Denoiser` | `utils/types.py` | 内部、未被构造；全仓 8 处注释靠它指明对应的上游调用点 | 保留 + 标注 |
| `to_vae_range` / `from_vae_range` | `utils/media_io.py` | 内部镜像，无调用方 | 保留 + 标注 |
| `LTX_2_3_PARAMS` / `LTX_2_3_HQ_PARAMS` | `utils/constants.py` | 与各管线内联的默认值重复，未被使用 | 保留 + **加测试钉住一致性** |
| `post_process_latent`、`get_sigma_schedule`、`sigma_to_timestep`、`to_denoised`（G30） | `utils/`、`scheduler.py`、core `utils/diffusion.py` | 有测试、无生产调用方 | 保留 + 标注 |

- **理由**：删除公开镜像会破坏下游（仓库文档本身表明下游 app 在用这些 API），而功能收益为零；`utils/helpers.py, types.py` 的既定职责就是"上游同名编排辅助与类型"。死代码的成本是"下一个读者误以为它是活的"，标注即可消除。
- **影响**：M4 无破坏性变更（不触发 `y` bump）；真正要改的是 G21——`block_streaming.py:375,518` 跨模块导入 `lora_adapters` 的私有 `_in_out_features` / `_resolve`，提升为公开名。
- **备选（未采纳）**：按原验收删除全部未用符号，含公开的 `VideoUpsampler` → 破坏下游、功能零收益。
