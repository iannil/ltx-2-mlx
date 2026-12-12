# LTX-2 MLX Web Studio Design Specification

**Date:** 2026-12-12  
**Status:** Approved for review  
**Scope:** Full-featured local Web Studio (FastAPI backend + React/Vite/Tailwind frontend) covering all 14 `ltx-2-mlx` CLI capabilities on Apple Silicon.

---

## 1. Goals & Constraints

### Goals
- Provide a clean, macOS-native-feeling visual interface (light & dark themes) for running every `ltx-2-mlx` workflow locally without memorizing CLI flags.
- Support full feature parity across all 14 CLI subcommands:
  - **Create:** `generate` (`--distilled`, `--two-stage`, `--two-stages-hq`, `--one-stage`, `--dfr`), multi-anchor `--image`, Prompt Relay `--segment`, and `enhance`.
  - **Edit & Audio:** `a2v` (dev / `--distilled` / `--dfr`), `retake` (dev / `--distilled`), `extend` (dev / `--distilled`), `lipdub`.
  - **Control & HDR:** `ic-lora`, `hdr-ic-lora`, `demosaic`, `add-mosaic`.
  - **Train:** `slice` → `preprocess` → `train` (including YAML config viewing/editing and validation previews).
  - **Library & Models:** Output gallery with parameter recall, model pack discovery (`info`), and system status.
- Keep core MLX packages (`ltx-core-mlx`, `ltx-pipelines-mlx`, `ltx-trainer-mlx`) untouched and dependency-free of web frameworks.
- Prevent Apple Silicon unified-memory OOM and allow instant, clean job cancellation.

### Non-Goals
- Multi-user authentication, remote cloud deployment, or multi-GPU distributed scheduling (strictly single-user local studio bound to `127.0.0.1` by default).
- In-process persistent GPU model caching across different pipelines (intentionally avoided to guarantee full Metal memory reclamation on completion or cancellation).

---

## 2. Repository Layout & Packaging

```text
ltx-2-mlx/
├── packages/
│   ├── ltx-core-mlx/
│   ├── ltx-pipelines-mlx/
│   ├── ltx-trainer/
│   └── ltx-web-mlx/                    # New uv workspace member (optional extra: `web`)
│       ├── pyproject.toml
│       └── src/ltx_web_mlx/
│           ├── __init__.py
│           ├── cli.py                  # `ltx-2-mlx-ui` entrypoint (--host, --port, --open, --data-dir)
│           ├── server.py               # FastAPI app factory, routes, static SPA serving
│           ├── schemas.py              # Pydantic v2 models for all job types & API payloads
│           ├── command_builder.py      # Pure argv & CLI preview builder + validation
│           ├── job_manager.py          # Serial subprocess worker, SSE hub, JSON persistence
│           ├── model_scanner.py        # Local models/ & HF cache scanner (2.3 vs 2.5 detection)
│           ├── media_service.py        # Upload, ffprobe metadata, Range streaming, path guard
│           ├── training_service.py     # YAML config listing/reading/saving for ltx-trainer
│           └── static/                 # Built frontend bundle (gitignored or built via bun)
├── frontend/                           # React 19 + TypeScript + Vite + Tailwind CSS (managed with Bun)
│   ├── package.json
│   ├── vite.config.ts                  # Dev proxy to FastAPI + build output to packages/ltx-web-mlx/.../static
│   └── src/
│       ├── main.tsx
│       ├── App.tsx
│       ├── api/                        # Typed REST client & SSE hook
│       ├── store/                      # Global state (theme, active model, job queue, recall params)
│       ├── components/                 # Shared Apple-style primitives (Sidebar, TopBar, MediaInput, ImageAnchors, CliPreview, JobDrawer, ResultPanel)
│       └── workspaces/                 # Create, EditAudio, ControlHdr, Train, Library, Models
└── tests/
    └── web/                            # Backend pytest suite (no GPU / weights required)
```

### Root `pyproject.toml` Integration
- Add `web = ["ltx-web-mlx"]` to `[project.optional-dependencies]` and include `web` in `all`.
- Add `ltx-web-mlx = { workspace = true }` to `[tool.uv.sources]`.
- Expose console script `ltx-2-mlx-ui = "ltx_web_mlx.cli:main"` in `packages/ltx-web-mlx/pyproject.toml`.

---

## 3. Backend Architecture

### 3.1 `command_builder.py` (Pure, Deterministic, Safe)
- Accepts a typed `JobRequest` (discriminated union by `kind`: `generate`, `a2v`, `retake`, `extend`, `lipdub`, `ic_lora`, `hdr_ic_lora`, `demosaic`, `add_mosaic`, `slice`, `preprocess`, `train`, `enhance`).
- Resolves the executable (`sys.executable`, `"-m"`, `"ltx_pipelines_mlx.cli"`, ...) or `ltx-2-mlx` binary from the active venv, returning:
  - `argv: list[str]` (never passed through a shell; `shell=False` always)
  - `env_overrides: dict[str, str]` (e.g., `LTX2_COMPUTE_DTYPE=float16`)
  - `display_command: str` (properly shell-quoted `ltx-2-mlx ...` preview string)
  - `output_path: str | None` (auto-generated under `<data_dir>/outputs/<timestamp>_<kind>.mp4` if omitted)
- Enforces domain rules up front and raises structured `ValidationError` on violations:
  - Mutual exclusions (e.g., `--distilled` / `--dfr` reject `--cfg-scale`, `--stg-scale`, `--enable-teacache`; `--negative-prompt` on distilled/DFR requires `--nag`; `a2v --distilled` and `a2v --dfr` are mutually exclusive).
  - Model generation compatibility when model version is known (`2.3` rejects `--dfr`, `hdr-ic-lora`, `--video-decoder diffusion`, `--num-generated-keyframes`; `2.5` rejects `enhance`, `lipdub`, `--enable-teacache`).
  - Grid alignment helpers (frames on `8k + 1` grid; resolutions multiples of 64 for two-stage modes).

### 3.2 `job_manager.py` (Serial Subprocess Queue & SSE Hub)
- **Serial execution:** One background `asyncio` worker pulls queued jobs FIFO and runs at most one heavy GPU subprocess at a time, preventing Metal OOM.
- **Process lifecycle & clean cancellation:**
  - Launches subprocess with `start_new_session=True` so the child owns its process group.
  - Cancelling a `queued` job marks it `cancelled` immediately; cancelling a `running` job sends `SIGTERM` to the process group (`os.killpg`), escalating to `SIGKILL` after 5 seconds so all unified memory is freed cleanly.
- **Live telemetry & stepwise preview:**
  - Streams stdout/stderr line-by-line (capped ring buffer in memory + persisted log file `<data_dir>/logs/<job_id>.log`).
  - Parses progress patterns (stage transitions, step `i/N`, percentage, training `step`, `loss`, `lr`, `peak_memory_gb`) into structured `JobProgress` updates.
  - When `--stepwise-image-output-dir` is enabled, watches that directory during the run and emits `preview` SSE events whenever a new `.webp` frame appears.
- **Persistence:** Atomic JSON store at `<data_dir>/jobs.json` (default `<repo>/outputs/web_studio/jobs.json`) storing job metadata, original request parameters (for Library "Reuse Parameters"), CLI string, output path, error summary, and timestamps. On server restart, any previously `running`/`queued` job is cleanly marked `interrupted`.

### 3.3 `model_scanner.py`
- Discovers local model packs in:
  1. `<repo>/models/*`
  2. `~/.cache/huggingface/hub/models--*` (latest snapshot containing `split_model.json` or `embedded_config.json`)
  3. Any custom local paths registered by the user in `<data_dir>/models.json`
- Inspects a pack directory without loading tensors into RAM:
  - Detects `version`: `"2.5"` if `embedded_config.json` / Gemma-4 markers exist, else `"2.3"`.
  - Detects `quantization` (`bf16`, `q8`, `q4`, or `unknown`) from `quantize_config.json` or pack naming.
  - Computes total disk size, lists `.safetensors` components, and reports capabilities (`supports_dfr`, `supports_hdr`, `supports_auto_duration`, `supports_diffusion_vae`, `supports_enhance`, `supports_teacache`).

### 3.4 `media_service.py`
- **Uploads:** Saves browser-uploaded files to `<data_dir>/uploads/<uuid>_<sanitized_name>`.
- **Local paths:** Users may paste any local path directly (no redundant multi-GB copy).
- **Probing:** Runs `ffprobe -v quiet -print_format json -show_format -show_streams` (falling back gracefully if unavailable) to return width, height, fps, duration, frame count, and audio presence.
- **Streaming & Security:** `GET /api/media/file?path=...` validates that the resolved path is either inside `<data_dir>`, `<repo>/outputs`, or an explicitly recorded input/output path from `jobs.json`, and serves HTTP `206 Partial Content` (Range requests) for smooth video scrubbing.

### 3.5 REST & SSE API Surface
- `GET /api/system/info` — Host RAM (GB), Apple Silicon chip model (via `sysctl`), `ffmpeg`/`ffprobe` availability, installed extras (`trainer`, `hdr`, `demosaic`), default output directory.
- `GET /api/models` — List discovered & saved model packs with capability flags.
- `POST /api/models/inspect` — Inspect an arbitrary local directory or HF Repo ID (and optionally save it to bookmarks).
- `POST /api/media/upload` — Multipart file upload returning `{ path, url, metadata }`.
- `POST /api/media/probe` — Probe a local file path returning `{ exists, kind, width, height, fps, duration, num_frames, has_audio }`.
- `GET /api/media/file` — Range-enabled media streaming/download.
- `POST /api/jobs/preview-command` — Validate a `JobRequest` and return `{ valid, command, argv, warnings, errors }`.
- `POST /api/jobs` — Enqueue a job, returning `201` with the created `JobRecord`.
- `GET /api/jobs` — List jobs (filterable by `kind`, `status`, `limit`).
- `GET /api/jobs/{job_id}` — Fetch full job record + recent log lines + stepwise preview URLs.
- `POST /api/jobs/{job_id}/cancel` — Cancel queued or running job.
- `DELETE /api/jobs/{job_id}` — Delete job record (optional `?delete_files=true`).
- `GET /api/jobs/{job_id}/events` — SSE stream (`status`, `progress`, `log`, `preview`, `done`).
- `GET /api/training/configs` — List YAML configs in `packages/ltx-trainer/configs/` and `<data_dir>/training_configs/`.
- `GET /api/training/configs/{name}` & `PUT /api/training/configs/{name}` — Read/save YAML configs.

---

## 4. Frontend Design & UX

### 4.1 Visual System (Apple Native Minimalism)
- **Themes:** Light & Dark modes toggled via top bar (persisted in `localStorage`, defaulting to system `prefers-color-scheme`).
  - Light: `#F5F5F7` canvas, `#FFFFFF` elevated cards, `rgba(0,0,0,0.08)` hairline borders, `#1D1D1F` primary ink, `#6E6E73` secondary ink, `#0071E3` accent.
  - Dark: `#141416` canvas, `#1E1E21` elevated cards, `rgba(255,255,255,0.10)` hairline borders, `#F5F5F7` primary ink, `#98989D` secondary ink, `#0A84FF` accent.
- **Typography:** System SF Pro stack for UI; SF Mono + `tabular-nums` for dimensions, frame counts, seeds, progress percentages, and CLI previews.
- **Layout:** Fixed left translucent sidebar (`220px`), compact top status bar (`52px`), two-column workspace body (scrollable form pane on the left, sticky preview/result/CLI pane on the right), and slide-over Job Queue drawer.

### 4.2 Workspaces
1. **Create (`generate`):**
   - Mode segmented control: `Distilled` | `Two-Stage` | `Two-Stage HQ` | `One-Stage` | `DFR (Experimental)`.
   - Prompt textarea with one-click `Enhance` action (enabled on 2.3 packs) and optional `Prompt Relay (--segment)` timeline builder.
   - Multi-anchor `Images (--image)` list: drag-and-drop or local path, frame index (`0`, `last`, or custom int), strength slider, binding (`auto`/`replace`/`guide`).
   - Quick presets for resolution (`512×768`, `768×512`, `704×480`, `1280×704`, `1920×1024`) and frames (`25`, `49`, `97`, `121`, `193`), plus "Auto Duration" toggle on 2.5 packs.
   - Collapsible **Advanced Settings**: `--low-ram`, `--tile-frames` / `--tile-spatial`, `--negative-prompt`, `--nag`, `--cfg-scale`, `--stg-scale`, `--enable-teacache`, `--video-decoder diffusion`, `--stepwise-image-output-dir`, `--no-audio`, `--lora`, `LTX2_COMPUTE_DTYPE=float16`.
2. **Edit & Audio (`a2v`, `retake`, `extend`, `lipdub`):**
   - Sub-tabs for each workflow with Beta/Experimental badges.
   - Video/Audio dropzones + local path input with automatic `ffprobe` metadata readout (e.g., showing total latent frames for `retake --start/--end`).
3. **Control & HDR (`ic-lora`, `hdr-ic-lora`, `demosaic`, `add-mosaic`):**
   - Sub-tabs for IC-LoRA control video/image, HDR SDR-to-HDR (2.5 only, with colorspace & EXR options), Demosaic ROI restoration (detector mode, bbox/mask, window/overlap), and Add-Mosaic test pair generator.
4. **Train (`slice`, `preprocess`, `train`):**
   - 3-step horizontal workflow bar (`1. Slice` → `2. Preprocess` → `3. Train`).
   - Step 3 loads preset YAML templates (`lora_t2v.yaml`, `lora_v2v.yaml`, `lora_av_whisper.yaml`), exposes key fields visually (model, dataset, rank, lr, steps, `--low-ram`), supports raw YAML editing, and displays live step/loss/RAM metrics.
5. **Library:**
   - Grid of completed outputs with video thumbnail/inline playback, badge for mode/resolution/duration, **Reuse Parameters** button (hydrates the originating workspace), download, and delete.
6. **Models & System:**
   - Displays local discovered packs with 2.3/2.5 badges, quantization, disk footprint, component file list, "Set as Default" button, and an "Add Local Path / HF Repo" inspector.

---

## 5. Error Handling & Testing

### Error Handling
- Client-side immediate validation + server-side `command_builder` authoritative validation returning field-level messages.
- Friendly error banners extracted from subprocess stderr for common failure modes: gated HuggingFace LoRA access, missing optional extras (`uv sync --extra hdr` / `demosaic` / `trainer`), missing `ffmpeg`, or incompatible 2.3/2.5 options.

### Testing Strategy
- **Backend (`tests/web/`, run via `pytest` without Metal GPU or model weights):**
  - `test_command_builder.py`: verifies argv generation, quoting, validation, and 2.3/2.5 guards across all 14 CLI subcommands.
  - `test_model_scanner.py`: tests 2.3 vs 2.5 detection, quantization parsing, and custom model inspection on temp directories.
  - `test_job_manager.py`: runs lightweight dummy Python subprocesses to verify FIFO serial queuing, progress parsing, stepwise `.webp` detection, `SIGTERM` cancellation, and JSON persistence recovery.
  - `test_api.py`: FastAPI `TestClient` tests for system info, models, uploads, path-traversal blocking, job CRUD, and command preview.
- **Frontend:**
  - `bun run typecheck` (`tsc --noEmit`) and `bun run build` must succeed with zero errors.
  - End-to-end smoke verification against a live local `ltx-2-mlx-ui` server.
