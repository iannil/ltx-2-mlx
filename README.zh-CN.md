<div align="center">

# ltx-2-mlx

**在 Apple Silicon 上本地生成电影级视频与 48kHz 立体声音频。**

[English](README.md) | **简体中文**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Platform: Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-MLX%20Metal-black.svg)](https://github.com/ml-explore/mlx)
[![Version](https://img.shields.io/badge/version-0.18.0-green.svg)](pyproject.toml)
[![GitHub Stars](https://img.shields.io/github/stars/iannil/ltx-2-mlx?style=social)](https://github.com/iannil/ltx-2-mlx)
[![Last Commit](https://img.shields.io/github/last-commit/iannil/ltx-2-mlx)](https://github.com/iannil/ltx-2-mlx/commits/master)

</div>

[Lightricks/LTX-2](https://github.com/Lightricks/LTX-2)（LTX-2.3 与 LTX-2.5）的纯 MLX 移植版，原生运行于 Apple Metal——无需 CUDA、无需云端 GPU 账单、无 PyTorch 运行时开销。支持文生视频、图生视频、音生视频、局部重绘/续写、IC-LoRA、HDR 与自定义 LoRA 训练，16–64 GB 内存的 Mac 均可流畅运行。

⭐ **如果在 Mac 上本地跑 LTX-2 帮你省下了云端 GPU 费用，欢迎 [给项目点个 Star](https://github.com/iannil/ltx-2-mlx)**，让更多 Apple Silicon 开发者看到它。

```mermaid
graph LR
    A[文本 / 图片 / 音频 / 视频] --> B[ltx-pipelines-mlx<br/>CLI 与 Python API]
    B --> C[ltx-core-mlx<br/>DiT · Gemma 3/4 · 音视频 VAE]
    C --> D[Apple Silicon Metal<br/>分块流式加载 · 模态分块]
    D --> E[MP4 + 48kHz 音频 / HDR EXR]
    A -.-> F[ltx-trainer-mlx<br/>Flow-Matching LoRA 训练]
    F --> C
```

---

## 快速开始

**环境要求**：Apple Silicon Mac（M1–M5）、macOS、Python 3.11+、[`uv`](https://docs.astral.sh/uv/)、`ffmpeg`，以及 16 GB+ 内存（int8 推荐 32 GB+；16 GB 可使用 int4 或开启 `--low-ram`）。

```bash
git clone https://github.com/iannil/ltx-2-mlx.git
cd ltx-2-mlx
uv sync --all-extras
uv run ltx-2-mlx generate --model <model-pack> --two-stage --prompt "A sunset over the ocean" -f 97 --frame-rate 24 -o sunset.mp4
```

### Web Studio（本地可视化界面）

不想记 CLI 参数？直接启动内置的本地可视化工作台（`ltx-web-mlx`），一站式覆盖视频生成、音视频编辑、IC-LoRA、HDR、去马赛克、LoRA 训练、作品画廊与模型管理：

```bash
uv sync --extra web
uv run ltx-2-mlx-ui --open
```

启动后默认访问 `http://127.0.0.1:7860`，支持明/暗主题切换、LTX-2.3 / LTX-2.5 权重包自动识别、拖放上传素材、串行防 OOM 任务队列（支持随时取消）、Stepwise 动态预览与历史参数一键复用。如需二次开发前端（`frontend/`），可执行 `cd frontend && bun install && bun run dev`（使用 `bun run build` 重新打包静态资源）。

> **`--model` 为必填项**：可传入本地预转换的 MLX 权重目录或 HuggingFace 仓库 ID（见[预转换权重](#预转换权重)）。不确定该选哪条管线？查看 [`docs/PIPELINES.md` 决策树](docs/PIPELINES.md#which-pipeline) 与 [生产就绪度矩阵](docs/PIPELINE_MATURITY.md)。

### 常用 CLI 示例

```bash
# 极速蒸馏两阶段生成（LTX-2.5 省略 -f 时自动预测时长）
ltx-2-mlx generate --model <ltx-2.5-pack> --distilled -p "A heavy wooden door creaks open" --frame-rate 24 -o out.mp4

# 图生视频（多锚点：同时锁定首帧与尾帧）
ltx-2-mlx generate --model <pack> --two-stage -p "Smooth camera pan" --image start.png 0 1.0 --image end.png last 1.0 -f 97 --frame-rate 24 -o i2v.mp4

# 低内存流式加载：16 GB Mac 跑 q8 / 32 GB Mac 跑 bf16
ltx-2-mlx generate --model <pack> --two-stage --low-ram -p "A cat walking in Tokyo" -f 97 --frame-rate 24 -o low_ram.mp4

# 长视频或 1080p 渲染：叠加 --low-ram 与模态分块
ltx-2-mlx generate --model <pack> --two-stages-hq --low-ram --tile-spatial 2 --tile-overlap 4 -H 1024 -W 1920 -f 97 --frame-rate 24 -p "1080p ocean cliff" -o hd.mp4

# 音生视频 / 片段重绘 / 视频续写 / IC-LoRA 控制生成
ltx-2-mlx a2v --model <pack> -p "Music video" --audio music.wav --frame-rate 24 -o a2v.mp4
ltx-2-mlx retake --model <pack> -p "New action" --video source.mp4 --start 1 --end 3 -o retake.mp4
ltx-2-mlx extend --model <pack> --distilled -p "Continue the scene" --video source.mp4 --extend-frames 4 -o extended.mp4
ltx-2-mlx ic-lora --model <pack> -p "Scene" --lora control.safetensors 1.0 --video-conditioning depth.mp4 1.0 --frame-rate 24 -o ic.mp4
```

---

## 核心特性

- **16–64 GB Mac 稳跑不 OOM** — `--low-ram` 通过 mmap 按块流式加载 Transformer 层（q8 适配 16 GB，bf16 适配 32 GB），配合模态分块（`--tile-frames` / `--tile-spatial`）压低 $O(N^2)$ 注意力显存，轻松解锁长片段与 1080p+ 渲染。
- **完整支持 LTX-2.5 与 LTX-2.3，自动识别** — 放入 bf16 / int8 / int4 权重包即可自动探测版本，无需额外参数；2.5 权重自带 Gemma-4 编码器、自动时长预测（`DurationHead`）、DFR 细节增强（`--dfr`）与单阶段 ACEScct SDR→HDR（`hdr-ic-lora`）。
- **音画原生同步（48 kHz 立体声）** — 统一支持文生视频、多锚点图生视频（`--image`）、音频驱动视频（`a2v`），以及既有视频的局部重绘（`retake`）、续写（`extend`）与实验性口型同步（`lipdub`）。
- **无需重训即可精细控场** — 通过 Prompt Relay（`--segment`）在时间轴上分段接力提示词，用 IC-LoRA 引入深度/姿态/边缘控制，并支持负向提示词（`--negative-prompt`）及蒸馏路径下的归一化注意力引导（`--nag`）。
- **第 4 步就能发现动作崩坏，不用干等 15 分钟** — `--stepwise-image-output-dir` 每隔 N 步解码一段动态 WebP 预览（开销与总视频长度无关，15 分钟任务仅增约 7% 耗时）。
- **在 Mac 上直接微调自定义 LoRA** — `ltx-trainer-mlx` 提供三步式 Flow-Matching 训练流水线（`slice` → `preprocess` → `train`），覆盖 T2V、V2V IC-LoRA 与音视频联合训练，并支持梯度检查点（`--low-ram`）。
- **对齐上游的 Python API 与纯 MLX 内核** — 三个清晰的 workspace 包（`ltx-core-mlx`、`ltx-pipelines-mlx`、`ltx-trainer-mlx`），零 PyTorch 运行时依赖。

---

## Python API

所有公开管线类均与上游 `Lightricks/LTX-2` 保持一致：

```python
from ltx_pipelines_mlx import TI2VidTwoStagesPipeline

pipe = TI2VidTwoStagesPipeline(model_dir="<model-pack>")
pipe.generate_and_save(
    prompt="A sunset over the ocean with waves crashing",
    output_path="sunset.mp4",
    height=480,
    width=704,
    num_frames=97,
    frame_rate=24.0,
    seed=42,
    image="photo.jpg",  # 可选：图生视频
)
```

其他可直接替换的管线类：
- `DistilledPipeline` — 最快（8+3 步蒸馏，半分辨率生成 + 超分 + 精修）
- `TI2VidTwoStagesHQPipeline` — 画质最高（`res_2s` 二阶采样器 + CFG/STG）
- `TI2VidOneStagePipeline` — 全分辨率单阶段 dev + CFG，不依赖超分模型
- `A2VidPipelineTwoStage` — 音频驱动视频生成
- `RetakePipeline` — 同时提供 `retake_from_video(...)` 与 `extend_from_video(...)`

---

## LTX-2.5 支持情况

LTX-2.5 权重包通过 `embedded_config.json` **自动识别**，且内置 Gemma-4 文本编码器（无需额外下载 `mlx-community` Gemma 权重）。使用 2.5 权重包时 `-f/--frames` 可省略：系统会调用 `DurationHead` 根据提示词自动预测时长（可用 `--auto-duration MIN:MAX` 限制秒数范围；2.3 权重包仍必须显式指定 `-f`）。

| 能力 | LTX-2.5 状态 |
| :--- | :--- |
| `--distilled` / `--two-stage` / `--two-stages-hq` / `--one-stage` | 已支持（2.5 `--distilled` 使用 euler-ancestral，2.3 保持确定性 Euler） |
| `DurationHead` 自动时长（省略 `-f` / `--auto-duration MIN:MAX`） | 所有 `generate` 模式均已支持（仅 2.5） |
| `a2v`、`retake`、`extend`（含 `--distilled` / `--low-ram`） | 已支持（`a2v --distilled` / `--dfr` 为实验性） |
| `ic-lora` 与 `--dfr`（细节增强 IC-LoRA） | 已支持（兼容 Lightricks 官方 2.5 IC-LoRA；细节 LoRA 需在 HF 同意协议） |
| `hdr-ic-lora`（ACEScct SDR → BT.2020 HLG + EXR） | 已支持，仅 2.5（实验性；需 `uv sync --extra hdr` 与支持 `libx265` 的 ffmpeg） |
| Prompt Relay（`--segment`）与模态分块（`--tile-*`） | 已支持（已在 2.5 端到端验证） |
| 扩散视频解码器（`--video-decoder diffusion`） | 实验性可选开启（默认仍为卷积 VAE） |
| `lipdub` / `enhance` / `--enable-teacache` | `lipdub` 等待官方 2.5 Dub-It LoRA；`enhance`（Gemma 3）与 TeaCache 仅限 2.3 |

---

## 预转换权重

支持任意通过 `mlx-forge` 预转换为 MLX 布局的本地目录或 HuggingFace 仓库 ID：

| 规格 | 权重包命名示例 | 磁盘占用 | 推荐内存 |
| :--- | :--- | :--- | :--- |
| LTX-2.3 bf16 | `<account>/ltx-2.3-mlx` | ~42 GB | 64 GB+，或开启 `--low-ram` 用 32 GB |
| LTX-2.3 int8 | `<account>/ltx-2.3-mlx-q8` | ~26 GB | 32 GB+，或开启 `--low-ram` 用 16 GB |
| LTX-2.3 int4 | `<account>/ltx-2.3-mlx-q4` | ~12 GB | 16 GB+ |
| LTX-2.5 bf16 | `<account>/ltx-2.5-mlx` | ~120 GB | 32 GB+ 配合 `--low-ram` |
| LTX-2.5 int8 | `<account>/ltx-2.5-mlx-q8` | ~75 GB | 32–64 GB+（2.5 推荐） |
| LTX-2.5 int4 | `<account>/ltx-2.5-mlx-q4` | ~47 GB | 画质略降，体积更小 |

> 2.5 权重包同时包含 dev 与 distilled 两套 Transformer 及 Gemma-4 编码器；磁盘占用为完整下载体积，单次推理仅加载所需组件。

---

## 训练（`ltx-trainer-mlx`）

三条命令完成 LoRA 微调（切片 → 预处理 → 训练）：

```bash
# 1. 将长视频切分为规范训练片段（保留音频）
ltx-2-mlx slice ~/footage/*.mp4 --interval 4 --fps 24 --res 384x384 \
  --caption-template "a person whispering softly into a microphone, close-up" -o ./clips

# 2. 预计算潜变量与文本条件（音视频联合加 --with-audio；V2V 加 --reference-videos）
ltx-2-mlx preprocess --videos ./clips --captions ./clips --model <model-pack> -o ./data

# 3. 启动训练（64 GB Mac 跑 dev 模型可加 --low-ram 开启梯度检查点）
ltx-2-mlx train --config packages/ltx-trainer/configs/lora_t2v.yaml
```

[`packages/ltx-trainer/configs/`](packages/ltx-trainer/configs/) 内置三份开箱即用配置：
- `lora_t2v.yaml` — 文生视频 LoRA（视频分支 Flow-Matching）
- `lora_v2v.yaml` — 视频到视频 IC-LoRA（需配合 `preprocess --reference-videos`；可用 `ltx-2-mlx add-mosaic --random-mosaic` 合成去马赛克成对素材）
- `lora_av_whisper.yaml` — 音视频联合 LoRA

<details>
<summary>编程式训练回调（Python API：<code>step_callback</code> 与 <code>metrics_callback</code>）</summary>

```python
from pathlib import Path
import yaml
from ltx_trainer_mlx.config import LtxTrainerConfig
from ltx_trainer_mlx.trainer import LtxvTrainer, StepMetrics

def on_step(step: int, total_steps: int, sampled_video_paths: list[Path]) -> None:
    print(f"{step}/{total_steps}: {len(sampled_video_paths)} validation video(s)")

def on_metrics(metrics: StepMetrics) -> None:
    print(metrics.step, metrics.loss, metrics.lr, metrics.step_time_s, metrics.peak_memory_gb)

trainer = LtxvTrainer(LtxTrainerConfig(**yaml.safe_load(open("lora_t2v.yaml"))))
trainer.train(step_callback=on_step, metrics_callback=on_metrics)
```

`metrics_callback` 不引入额外 GPU 同步；发生异常时会自动记录日志并停用自身，不会中断训练。

</details>

---

## Claude Code / AI Agent 集成

仓库内置完整的 [`CLAUDE.md`](CLAUDE.md) 架构说明与确定性 CLI 子命令，方便 Claude Code、Cursor、Antigravity 等编程 Agent 直接调用与二次开发。

在你的项目 `CLAUDE.md` 中直接引用：

```markdown
@ltx-2-mlx/CLAUDE.md
```

在 Agent 高频迭代循环中，推荐使用 `scripts/fast_check.py` 执行极速本地校验：

```bash
uv run python scripts/fast_check.py          # 并行 ruff + ty + 增量 pytest（热缓存 ~0.6s）
uv run python scripts/fast_check.py --full   # 全量非 slow 测试并行执行（-n 8，~15s）
uv run python scripts/fast_check.py --z3     # 纯 Z3 形式化不变量证明（~0.3s，无需 Metal）
```

---

## 开发指南

### 运行测试与覆盖率

```bash
uv sync --all-extras
uv run python scripts/fast_check.py --full
# 或运行带覆盖率下限检查的标准 pytest（pyproject.toml 当前 fail_under = 75%）：
uv run pytest tests/ -m "not slow" --cov=packages --cov-report=term
```

未安装权重包时，依赖权重的测试会自动跳过。LTX-2.3 权重默认从 HuggingFace 缓存探测；LTX-2.5 权重依次查找环境变量 `LTX25_Q8_DIR`、`<repo>/models/ltx-2.5-mlx-q8` 与 `~/Work/mlx/models/ltx-2.5-mlx-q8`。

### 评估 MLX 升级数值差异

升级 `mlx` 前后分层采集数值指纹（`量化矩阵乘 → 文本嵌入 → 潜变量 → MP4`）：

```bash
uv run python scripts/mlx_upgrade_report.py -o before.json
uv lock --upgrade-package mlx --upgrade-package mlx-metal && uv sync --all-extras
uv run python scripts/mlx_upgrade_report.py -o after.json
uv run python scripts/mlx_upgrade_report.py --compare before.json after.json
```

---

## 参考资料

<details>
<summary><strong>分步预览、环境变量与帧数网格（<code>8k + 1</code>）</strong></summary>

### 分步预览（`--stepwise-image-output-dir`）

每隔 N 步解码一小段动态 WebP（`--stepwise-interval N`、`--stepwise-frames 8` → 57 像素帧 / 约 2.3s @ 25 fps、`--stepwise-frame I`），支持 `generate`、`a2v`、`retake`、`extend`、`ic-lora`、`lipdub`。单次预览开销与视频总时长无关（15 分钟两阶段任务默认仅增约 7%），但需注意 VAE 解码器常驻会提高峰值内存占用。

### 环境变量

- `LTX2_COMPUTE_DTYPE=float16` — 可选开启 float16 注意力与前馈计算（实测 M1 Max 2.5 q8 I2V 渲染从 701s 缩短至 563s）
- Watchdog、Gemma 长度限制及低内存相关环境变量详见 [docs/PIPELINES.md § Speed](docs/PIPELINES.md#speed) 与 [§ Memory](docs/PIPELINES.md#memory)。

### 帧数网格（`8k + 1`）

视频 VAE 时间压缩率为 8×，帧数需满足 `8k + 1`（不在网格上的输入会自动向下取整并打印警告）：

| 帧数 | 时长 @ 24 fps | 潜变量帧数 | 说明 |
| :--- | :--- | :--- | :--- |
| 9 | 0.4s | 2 | 最小冒烟测试 |
| 25 | 1.0s | 4 | 短片段 |
| 49 | 2.0s | 7 | |
| 97 | 4.0s | 13 | `a2v` / `ic-lora` 默认值 |
| 121 | 5.0s | 16 | |
| 193 | 8.0s | 25 | 需 64 GB+ 内存（或开启 `--tile-frames`） |

</details>

<details>
<summary><strong>Workspace 包结构与外部资源</strong></summary>

| 包名 | 职责 |
| :--- | :--- |
| `ltx-core-mlx` | DiT、卷积与扩散视频 VAE、音频 VAE/Vocoder、Gemma 3/4 编码器、条件控制与引导 |
| `ltx-pipelines-mlx` | CLI 与全套管线：T2V、I2V、A2V、Retake、Extend、Distilled、DFR、IC-LoRA、HDR IC-LoRA、LipDub |
| `ltx-trainer-mlx` | Flow-Matching LoRA 微调、数据集预处理与视频切片 |

- [Lightricks/LTX-2](https://github.com/Lightricks/LTX-2) — 上游参考实现
- [ml-explore/mlx](https://github.com/ml-explore/mlx) — Apple Silicon 机器学习框架
- [docs/PIPELINES.md](docs/PIPELINES.md) — 完整参数矩阵与管线卡片
- [docs/PIPELINE_MATURITY.md](docs/PIPELINE_MATURITY.md) — Stable / Beta / Experimental 成熟度说明

</details>

---

## 贡献与社区

欢迎提交 PR 与问题反馈。提交 PR 前请先运行 `uv run python scripts/fast_check.py --full`。

- **GitHub Issues** — Bug 反馈与可复现回归问题
- **GitHub Discussions** — 使用交流、作品展示与功能建议
- **Pull Requests** — 遵循 Conventional Commits 规范（`feat:`、`fix:`、`docs:`）

## 开源协议

[MIT](LICENSE)

---

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=iannil/ltx-2-mlx&type=Date)](https://star-history.com/#iannil/ltx-2-mlx&Date)
