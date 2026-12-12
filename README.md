<div align="center">

# ltx-2-mlx

**Generate cinema-grade video and 48kHz audio locally on Apple Silicon.**

**English** | [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Platform: Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-MLX%20Metal-black.svg)](https://github.com/ml-explore/mlx)
[![Version](https://img.shields.io/badge/version-0.18.0-green.svg)](pyproject.toml)
[![GitHub Stars](https://img.shields.io/github/stars/iannil/ltx-2-mlx?style=social)](https://github.com/iannil/ltx-2-mlx)
[![Last Commit](https://img.shields.io/github/last-commit/iannil/ltx-2-mlx)](https://github.com/iannil/ltx-2-mlx/commits/master)

</div>

Pure MLX port of [Lightricks/LTX-2](https://github.com/Lightricks/LTX-2) (LTX-2.3 & LTX-2.5) running natively on Apple Metal — no CUDA, no cloud GPU bills, and no PyTorch runtime overhead. Generate synchronized video and 48 kHz stereo audio from text, images, audio, or control videos, and fine-tune custom LoRAs on 16–64 GB Macs.

⭐ **If running LTX-2 natively on your Mac saves you cloud GPU bills, [star this repo](https://github.com/iannil/ltx-2-mlx)** — it helps others find the project.

```mermaid
graph LR
    A[Text / Image / Audio / Video] --> B[ltx-pipelines-mlx<br/>CLI & Python API]
    B --> C[ltx-core-mlx<br/>DiT · Gemma 3/4 · Audio/Video VAE]
    C --> D[Apple Silicon Metal<br/>Block Streaming · Modality Tiling]
    D --> E[MP4 + 48kHz Audio / HDR EXR]
    A -.-> F[ltx-trainer-mlx<br/>Flow-Matching LoRA]
    F --> C
```

---

## Quick Start

**Prerequisites:** macOS on Apple Silicon (M1–M5), Python 3.11+, [`uv`](https://docs.astral.sh/uv/), `ffmpeg`, and 16 GB+ RAM (32 GB+ recommended for int8; 16 GB works with int4 or `--low-ram`).

```bash
git clone https://github.com/iannil/ltx-2-mlx.git
cd ltx-2-mlx
uv sync --all-extras
uv run ltx-2-mlx generate --model <model-pack> --two-stage --prompt "A sunset over the ocean" -f 97 --frame-rate 24 -o sunset.mp4
```

### Web Studio (Local Visual UI)

Prefer a visual interface? Launch the built-in local Web Studio (`ltx-web-mlx`) covering generation, audio/video editing, IC-LoRA, HDR, demosaic, LoRA training, output gallery, and model management:

```bash
uv sync --extra web
uv run ltx-2-mlx-ui --open
```

The Studio runs locally at `http://127.0.0.1:7860` with light/dark themes, automatic LTX-2.3 / LTX-2.5 pack detection, drag-and-drop media inputs, serial OOM-safe job execution with instant cancellation, stepwise WebP previews, and one-click parameter recall. To develop the frontend (`frontend/`) with hot reload, run `cd frontend && bun install && bun run dev` (build static assets with `bun run build`).

> **`--model` is required**: pass a local pre-converted MLX pack directory or a HuggingFace repo ID (see [Pre-converted Weights](#pre-converted-weights)). Not sure which pipeline to use? See the [decision tree in `docs/PIPELINES.md`](docs/PIPELINES.md#which-pipeline) and [production readiness matrix](docs/PIPELINE_MATURITY.md).

### Common CLI Recipes

```bash
# Fast distilled two-stage (LTX-2.5 auto-predicts duration when -f is omitted)
ltx-2-mlx generate --model <ltx-2.5-pack> --distilled -p "A heavy wooden door creaks open" --frame-rate 24 -o out.mp4

# Image-to-Video (multi-anchor: pin start and end frames)
ltx-2-mlx generate --model <pack> --two-stage -p "Smooth camera pan" --image start.png 0 1.0 --image end.png last 1.0 -f 97 --frame-rate 24 -o i2v.mp4

# 16 GB Mac (q8) or 32 GB Mac (bf16) with block streaming
ltx-2-mlx generate --model <pack> --two-stage --low-ram -p "A cat walking in Tokyo" -f 97 --frame-rate 24 -o low_ram.mp4

# Long or 1080p renders: stack --low-ram with modality tiling
ltx-2-mlx generate --model <pack> --two-stages-hq --low-ram --tile-spatial 2 --tile-overlap 4 -H 1024 -W 1920 -f 97 --frame-rate 24 -p "1080p ocean cliff" -o hd.mp4

# Audio-to-Video / Retake / Extend / IC-LoRA
ltx-2-mlx a2v --model <pack> -p "Music video" --audio music.wav --frame-rate 24 -o a2v.mp4
ltx-2-mlx retake --model <pack> -p "New action" --video source.mp4 --start 1 --end 3 -o retake.mp4
ltx-2-mlx extend --model <pack> --distilled -p "Continue the scene" --video source.mp4 --extend-frames 4 -o extended.mp4
ltx-2-mlx ic-lora --model <pack> -p "Scene" --lora control.safetensors 1.0 --video-conditioning depth.mp4 1.0 --frame-rate 24 -o ic.mp4
```

---

## Key Features

- **Fits 16–64 GB Macs without OOM** — `--low-ram` streams transformer blocks from mmap'd safetensors (q8 fits 16 GB, bf16 fits 32 GB) and modality tiling (`--tile-frames`, `--tile-spatial`) caps $O(N^2)$ attention for long or 1080p+ clips.
- **Full LTX-2.5 & LTX-2.3 support, auto-detected** — drop in any bf16, int8, or int4 pack with no version flag; LTX-2.5 packs bundle Gemma-4, auto-predicted clip duration (`DurationHead`), DFR detailing (`--dfr`), and single-stage ACEScct SDR-to-HDR (`hdr-ic-lora`).
- **Synchronized video + 48 kHz stereo audio** — generate joint audio-video from text, animate multi-anchor images (`--image`), drive visuals from audio (`a2v`), or edit existing clips (`retake`, `extend`, experimental `lipdub`).
- **Fine-grained creative control without retraining** — sequence local prompts across the timeline with Prompt Relay (`--segment`), steer motion/structure via IC-LoRA (`depth`/`pose`/`edges`), or apply `--negative-prompt` and `--nag` (Normalized Attention Guidance on distilled runs).
- **Catch motion defects at step 4, not minute 15** — `--stepwise-image-output-dir` decodes a short animated WebP motion window every N steps (~7% overhead, independent of clip length).
- **Train custom LoRAs natively on Apple Silicon** — `ltx-trainer-mlx` provides a 3-command flow-matching pipeline (`slice` → `preprocess` → `train`) for T2V, V2V IC-LoRA, and joint audio-video LoRAs with gradient checkpointing (`--low-ram`).
- **Upstream-mirrored Python API & pure MLX core** — three clean workspace packages (`ltx-core-mlx`, `ltx-pipelines-mlx`, `ltx-trainer-mlx`) with zero PyTorch runtime dependency.

---

## Python API

Every public pipeline class mirrors upstream `Lightricks/LTX-2`:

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
    image="photo.jpg",  # optional I2V
)
```

Other drop-in pipeline classes:
- `DistilledPipeline` — fastest (8+3 steps, half-res + upscale + refine)
- `TI2VidTwoStagesHQPipeline` — highest quality (`res_2s` second-order sampler + CFG/STG)
- `TI2VidOneStagePipeline` — full-res dev + CFG without upsampler
- `A2VidPipelineTwoStage` — audio-conditioned video generation
- `RetakePipeline` — both `retake_from_video(...)` and `extend_from_video(...)`

---

## LTX-2.5 Support

LTX-2.5 packs are **auto-detected** from `embedded_config.json` and bundle their own Gemma-4 text encoder (no separate `mlx-community` Gemma download). On 2.5 packs, `-f/--frames` is optional: omitting it lets `DurationHead` predict clip length from the prompt (clamp with `--auto-duration MIN:MAX`; on 2.3 packs, `-f` stays required).

| Capability | LTX-2.5 Status |
| :--- | :--- |
| `--distilled` / `--two-stage` / `--two-stages-hq` / `--one-stage` | Supported (`--distilled` uses euler-ancestral on 2.5, deterministic Euler on 2.3) |
| `DurationHead` (`-f` optional, `--auto-duration MIN:MAX`) | Supported on all `generate` modes (2.5 only) |
| `a2v`, `retake`, `extend` (plus `--distilled` / `--low-ram`) | Supported (`a2v --distilled` / `--dfr` experimental) |
| `ic-lora` & `--dfr` (detailing IC-LoRA) | Supported (official Lightricks 2.5 IC-LoRAs; detailing LoRA is gated on HF) |
| `hdr-ic-lora` (ACEScct SDR → BT.2020 HLG + EXR) | Supported, 2.5 only (experimental; requires `uv sync --extra hdr` + `libx265`) |
| Prompt Relay (`--segment`) & Modality Tiling (`--tile-*`) | Supported (validated e2e on 2.5) |
| Diffusion video decoder (`--video-decoder diffusion`) | Experimental opt-in (conv VAE remains default) |
| `lipdub` / `enhance` / `--enable-teacache` | `lipdub` awaits 2.5 Dub-It LoRA; `enhance` (Gemma 3) and TeaCache are 2.3-only |

---

## Pre-converted Weights

Bring any pre-converted MLX pack (local directory or HuggingFace repo ID converted via `mlx-forge`):

| Variant | Pack Layout | Disk Size | Recommended RAM |
| :--- | :--- | :--- | :--- |
| LTX-2.3 bf16 | `<account>/ltx-2.3-mlx` | ~42 GB | 64 GB+, or 32 GB with `--low-ram` |
| LTX-2.3 int8 | `<account>/ltx-2.3-mlx-q8` | ~26 GB | 32 GB+, or 16 GB with `--low-ram` |
| LTX-2.3 int4 | `<account>/ltx-2.3-mlx-q4` | ~12 GB | 16 GB+ |
| LTX-2.5 bf16 | `<account>/ltx-2.5-mlx` | ~120 GB | 32 GB+ with `--low-ram` |
| LTX-2.5 int8 | `<account>/ltx-2.5-mlx-q8` | ~75 GB | 32–64 GB+ (recommended for 2.5) |
| LTX-2.5 int4 | `<account>/ltx-2.5-mlx-q4` | ~47 GB | Lower quality, reduced footprint |

> 2.5 packs bundle both dev and distilled transformers plus Gemma-4; disk size is the full download, not what one pipeline loads into memory.

---

## Training (`ltx-trainer-mlx`)

Fine-tune a LoRA in three commands (`slice` → `preprocess` → `train`):

```bash
# 1. Slice raw footage into normalized training clips (retains audio)
ltx-2-mlx slice ~/footage/*.mp4 --interval 4 --fps 24 --res 384x384 \
  --caption-template "a person whispering softly into a microphone, close-up" -o ./clips

# 2. Precompute latents + text conditions (add --with-audio for AV, --reference-videos for V2V)
ltx-2-mlx preprocess --videos ./clips --captions ./clips --model <model-pack> -o ./data

# 3. Train (add --low-ram for gradient checkpointing on 64 GB Macs)
ltx-2-mlx train --config packages/ltx-trainer/configs/lora_t2v.yaml
```

Ready-made configs in [`packages/ltx-trainer/configs/`](packages/ltx-trainer/configs/):
- `lora_t2v.yaml` — Text-to-video LoRA (video branch flow matching)
- `lora_v2v.yaml` — Video-to-video IC-LoRA (requires `preprocess --reference-videos`; `ltx-2-mlx add-mosaic --random-mosaic` synthesizes paired demosaic clips)
- `lora_av_whisper.yaml` — Joint audio + video LoRA

<details>
<summary>Programmatic training hooks (Python API: <code>step_callback</code> &amp; <code>metrics_callback</code>)</summary>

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

`metrics_callback` adds no GPU sync and logs/disables itself on exception without aborting training.

</details>

---

## Claude Code / AI Agent Integration

`ltx-2-mlx` ships a full [`CLAUDE.md`](CLAUDE.md) architectural guide and deterministic CLI subcommands that coding agents (Claude Code, Cursor, Antigravity) can invoke directly.

Reference the repo instructions in your project's `CLAUDE.md`:

```markdown
@ltx-2-mlx/CLAUDE.md
```

Run fast local verification in agentic edit loops via `scripts/fast_check.py`:

```bash
uv run python scripts/fast_check.py          # Parallel ruff + ty + incremental pytest (~0.6s warm)
uv run python scripts/fast_check.py --full   # Full non-slow suite in parallel (-n 8, ~15s)
uv run python scripts/fast_check.py --z3     # Pure Z3 formal invariant proofs (~0.3s, no Metal needed)
```

---

## Development

### Running Tests & Coverage

```bash
uv sync --all-extras
uv run python scripts/fast_check.py --full
# Or standard pytest with coverage ratchet (fail_under = 75% in pyproject.toml):
uv run pytest tests/ -m "not slow" --cov=packages --cov-report=term
```

Weight-gated tests skip cleanly when no pack is present. LTX-2.3 packs are discovered in the HuggingFace cache; LTX-2.5 packs are resolved via `LTX25_Q8_DIR`, then `<repo>/models/ltx-2.5-mlx-q8`, then `~/Work/mlx/models/ltx-2.5-mlx-q8`.

### Judging an MLX Upgrade

Fingerprint numerics across layers (`quantized matmul → text embeddings → latents → MP4`) before and after upgrading `mlx`:

```bash
uv run python scripts/mlx_upgrade_report.py -o before.json
uv lock --upgrade-package mlx --upgrade-package mlx-metal && uv sync --all-extras
uv run python scripts/mlx_upgrade_report.py -o after.json
uv run python scripts/mlx_upgrade_report.py --compare before.json after.json
```

---

## Reference

<details>
<summary><strong>Stepwise Previews, Environment Variables &amp; Frame Count Grid</strong></summary>

### Stepwise Previews (`--stepwise-image-output-dir`)

Decode a short animated WebP window every N steps (`--stepwise-interval N`, `--stepwise-frames 8` → 57 pixel frames / ~2.3s @ 25 fps, `--stepwise-frame I`) on `generate`, `a2v`, `retake`, `extend`, `ic-lora`, and `lipdub`. Cost is independent of total clip length (~7% on a 15-minute two-stage run), though keeping the VAE decoder resident increases peak RAM.

### Environment Variables

- `LTX2_COMPUTE_DTYPE=float16` — opt-in float16 attention/FFN (e.g., 701s → 563s on M1 Max 2.5 q8 I2V)
- See [docs/PIPELINES.md § Speed](docs/PIPELINES.md#speed) and [§ Memory](docs/PIPELINES.md#memory) for watchdog, Gemma-length, and low-RAM environment variables.

### Frame Count Grid (`8k + 1`)

Video VAE temporal compression is 8×, so frame counts live on `8k + 1` (off-grid inputs floor down with a warning):

| Frames | Duration @ 24 fps | Latent frames | Notes |
| :--- | :--- | :--- | :--- |
| 9 | 0.4s | 2 | Minimal smoke test |
| 25 | 1.0s | 4 | Short clip |
| 49 | 2.0s | 7 | |
| 97 | 4.0s | 13 | Default for `a2v` / `ic-lora` |
| 121 | 5.0s | 16 | |
| 193 | 8.0s | 25 | Requires 64 GB+ RAM (or `--tile-frames`) |

</details>

<details>
<summary><strong>Workspace Packages &amp; Resources</strong></summary>

| Package | Role |
| :--- | :--- |
| `ltx-core-mlx` | DiT, Conv & Diffusion Video VAE, Audio VAE/Vocoder, Gemma 3/4 encoders, conditioning, guidance |
| `ltx-pipelines-mlx` | CLI and pipelines: T2V, I2V, A2V, Retake, Extend, Distilled, DFR, IC-LoRA, HDR IC-LoRA, LipDub |
| `ltx-trainer-mlx` | Flow-matching LoRA fine-tuning, dataset preprocessing, clip slicing |
| `ltx-web-mlx` | Local Web Studio (FastAPI + React SPA) via `ltx-2-mlx-ui` |

- [Lightricks/LTX-2](https://github.com/Lightricks/LTX-2) — upstream reference architecture
- [ml-explore/mlx](https://github.com/ml-explore/mlx) — Apple Silicon ML framework
- [docs/PIPELINES.md](docs/PIPELINES.md) — full flag matrix & pipeline cards
- [docs/PIPELINE_MATURITY.md](docs/PIPELINE_MATURITY.md) — Stable / Beta / Experimental status

</details>

---

## Contributing & Community

PRs and bug reports are welcome. Run `uv run python scripts/fast_check.py --full` before opening a PR.

- **GitHub Issues** — bug reports and reproducible regressions
- **GitHub Discussions** — usage questions, showcase renders, and feature ideas
- **Pull Requests** — follow conventional commits (`feat:`, `fix:`, `docs:`)

## License

[MIT](LICENSE)

---

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=iannil/ltx-2-mlx&type=Date)](https://star-history.com/#iannil/ltx-2-mlx&Date)
