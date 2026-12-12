# LTX-2 MLX Web Studio Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a full-featured, macOS-native-styled local Web Studio (`packages/ltx-web-mlx` + `frontend/`) providing visual workflows, live progress/stepwise previews, parameter recall, and serial OOM-safe job execution for all 14 `ltx-2-mlx` CLI capabilities.

**Architecture:** FastAPI backend (`ltx_web_mlx`) handles lightweight local metadata (model pack 2.3/2.5 detection, `ffprobe` media inspection, HTTP Range streaming, YAML training configs, JSON job persistence) in-process while executing all heavy GPU CLI subcommands in isolated, cancellable serial subprocesses with SSE streaming. The React + TypeScript + Vite + Tailwind frontend (built with Bun into `packages/ltx-web-mlx/src/ltx_web_mlx/static/`) is served directly by FastAPI via `ltx-2-mlx-ui`.

**Tech Stack:** Python 3.11+, FastAPI, Uvicorn, Pydantic v2, PyYAML, python-multipart, `uv` workspace; React 19, TypeScript, Vite, Tailwind CSS v4, Lucide Icons, `bun`.

**Spec:** [2026-12-12-web-studio-design.md](file:///Users/rong.zhu/Code/ltx-2-mlx/docs/superpowers/specs/2026-12-12-web-studio-design.md)

## Global Constraints
- Zero new runtime dependencies added to `ltx-core-mlx`, `ltx-pipelines-mlx`, or `ltx-trainer-mlx`; web dependencies live strictly under optional extra `web = ["ltx-web-mlx"]`.
- Never execute subprocesses with `shell=True`; always pass `argv: list[str]`.
- Bind server to `127.0.0.1` by default; guard `/api/media/file` against arbitrary filesystem traversal.
- Backend test suite (`tests/web/`) MUST pass without Metal GPU or model weight packs.
- Frontend MUST support both Light and Dark Apple-native themes and pass `bun run typecheck` and `bun run build` cleanly.

---

### Task 1: Workspace Package Scaffolding & Pydantic Schemas

**Files:**
- Create: `packages/ltx-web-mlx/pyproject.toml`
- Create: `packages/ltx-web-mlx/src/ltx_web_mlx/__init__.py`
- Create: `packages/ltx-web-mlx/src/ltx_web_mlx/schemas.py`
- Modify: `pyproject.toml:26-60`
- Test: `tests/web/test_schemas.py`

**Interfaces:**
- Produces: Pydantic models in `ltx_web_mlx.schemas`: `JobKind`, `JobStatus`, `ImageAnchor`, `LoraItem`, `SegmentItem`, `GenerateParams`, `A2VParams`, `RetakeParams`, `ExtendParams`, `LipDubParams`, `ICLoraParams`, `HDRICLoraParams`, `DemosaicParams`, `AddMosaicParams`, `SliceParams`, `PreprocessParams`, `TrainParams`, `EnhanceParams`, `JobRequest`, `JobProgress`, `JobRecord`, `ModelPackInfo`, `MediaProbeResult`, `CommandPreviewResponse`.

- [ ] **Step 1: Add `packages/ltx-web-mlx/pyproject.toml` and wire root `pyproject.toml`**
  - Define `ltx-web-mlx` package (`fastapi>=0.115`, `uvicorn[standard]>=0.32`, `pydantic>=2.9`, `python-multipart>=0.0.12`, `pyyaml>=6.0`) and console script `ltx-2-mlx-ui = "ltx_web_mlx.cli:main"`.
  - Add `web = ["ltx-web-mlx"]` and `ltx-web-mlx = { workspace = true }` to root `pyproject.toml`.
  - Run `uv sync --extra web --extra dev` to install dependencies into `.venv`.
- [ ] **Step 2: Write failing schema tests (`tests/web/test_schemas.py`)**
  - Test discriminating `JobRequest` for `generate`, `a2v`, `retake`, `extend`, `ic_lora`, `hdr_ic_lora`, `demosaic`, `train`, and rejecting invalid field bounds (e.g., negative steps, invalid binding).
- [ ] **Step 3: Implement `packages/ltx-web-mlx/src/ltx_web_mlx/schemas.py` and `__init__.py`**
  - Implement all typed request, response, model pack, media probe, and job persistence models.
- [ ] **Step 4: Run `uv run pytest tests/web/test_schemas.py -v` and verify PASS**

---

### Task 2: Pure CLI Command Builder & Validation

**Files:**
- Create: `packages/ltx-web-mlx/src/ltx_web_mlx/command_builder.py`
- Test: `tests/web/test_command_builder.py`

**Interfaces:**
- Consumes: `ltx_web_mlx.schemas` (`JobRequest` and all `*Params`).
- Produces: `BuiltCommand` dataclass (`argv: list[str]`, `env_overrides: dict[str, str]`, `display_command: str`, `output_path: str | None`, `stepwise_dir: str | None`, `warnings: list[str]`), `CommandValidationError(ValueError)` with `.errors: list[str]`, and `build_command(req: JobRequest, data_dir: Path, model_version: str | None = None, executable: list[str] | None = None) -> BuiltCommand`.

- [ ] **Step 1: Write failing tests (`tests/web/test_command_builder.py`)**
  - Test argv construction for all 14 CLI capabilities:
    - `generate` (`distilled`, `two-stage`, `two-stages-hq`, `one-stage`, `dfr` with temporal/spatial upscalings, `--image` anchors with binding/CRF, `--segment`, `--nag`, `--low-ram`, `--tile-*`, `--stepwise-image-output-dir`, `LTX2_COMPUTE_DTYPE=float16`).
    - `a2v` (dev, `--distilled`, `--dfr`), `retake` (dev, `--distilled`), `extend` (dev, `--distilled` with `--image`), `lipdub`.
    - `ic-lora`, `hdr-ic-lora`, `demosaic`, `add-mosaic`.
    - `slice`, `preprocess`, `train`, `enhance`.
  - Test validation errors: 2.3 pack rejecting `--dfr`/`hdr-ic-lora`/`--video-decoder diffusion`; 2.5 pack rejecting `enhance`/`lipdub`/`--enable-teacache`; `--distilled` rejecting `--cfg-scale` or `--negative-prompt` without `--nag`; auto-output path creation; off-grid frame warning.
- [ ] **Step 2: Run `uv run pytest tests/web/test_command_builder.py -v` and verify FAIL**
- [ ] **Step 3: Implement `command_builder.py`**
- [ ] **Step 4: Run `uv run pytest tests/web/test_command_builder.py -v` and verify PASS**

---

### Task 3: Model Scanner, Media Service & Training Config Service

**Files:**
- Create: `packages/ltx-web-mlx/src/ltx_web_mlx/model_scanner.py`
- Create: `packages/ltx-web-mlx/src/ltx_web_mlx/media_service.py`
- Create: `packages/ltx-web-mlx/src/ltx_web_mlx/training_service.py`
- Test: `tests/web/test_services.py`

**Interfaces:**
- Produces:
  - `ModelScanner(repo_root: Path, data_dir: Path, hf_cache_dir: Path | None = None)` with `.list_models() -> list[ModelPackInfo]`, `.inspect_model(path_or_repo: str, save: bool = False) -> ModelPackInfo`.
  - `MediaService(repo_root: Path, data_dir: Path)` with `.save_upload(filename: str, content: bytes) -> tuple[Path, MediaProbeResult]`, `.probe_file(path: str) -> MediaProbeResult`, `.resolve_allowed_file(path: str, allowed_extra: set[Path] | None = None) -> Path`.
  - `TrainingConfigService(repo_root: Path, data_dir: Path)` with `.list_configs() -> list[dict]`, `.read_config(name: str) -> dict`, `.save_config(name: str, yaml_text: str) -> dict`.

- [ ] **Step 1: Write failing tests (`tests/web/test_services.py`)**
  - Test 2.5 vs 2.3 detection (`embedded_config.json` + `quantize_config.json`), custom bookmark persistence, HF repo ID inspection fallback.
  - Test media upload filename sanitization, path traversal rejection (`../../etc/passwd` -> `PermissionError`), allowed workspace/output file resolution.
  - Test listing/reading/saving training YAML configs and rejecting invalid YAML.
- [ ] **Step 2: Run `uv run pytest tests/web/test_services.py -v` and verify FAIL**
- [ ] **Step 3: Implement `model_scanner.py`, `media_service.py`, `training_service.py`**
- [ ] **Step 4: Run `uv run pytest tests/web/test_services.py -v` and verify PASS**

---

### Task 4: Serial Subprocess JobManager, Telemetry & Persistence

**Files:**
- Create: `packages/ltx-web-mlx/src/ltx_web_mlx/job_manager.py`
- Test: `tests/web/test_job_manager.py`

**Interfaces:**
- Consumes: `schemas.JobRecord`, `schemas.JobStatus`, `schemas.JobProgress`, `command_builder.BuiltCommand`.
- Produces: `JobManager(data_dir: Path)` with `async start()`, `async stop()`, `enqueue(req: JobRequest, built: BuiltCommand) -> JobRecord`, `list_jobs(...) -> list[JobRecord]`, `get_job(job_id: str) -> JobRecord | None`, `get_logs(job_id: str, tail: int = 200) -> list[str]`, `async cancel(job_id: str) -> JobRecord`, `delete(job_id: str, delete_files: bool = False) -> bool`, `subscribe(job_id: str) -> AsyncIterator[dict]`, `extract_error_hint(logs: list[str]) -> str | None`.

- [ ] **Step 1: Write failing tests (`tests/web/test_job_manager.py`)**
  - Test serial FIFO execution using dummy Python scripts (`sys.executable -c ...`).
  - Test progress line parsing (`Step 3/8`, `40%`, training `step=5 loss=0.1234`), stepwise `.webp` preview file discovery, SSE event delivery.
  - Test cancelling a running subprocess terminates it promptly and sets status to `cancelled`.
  - Test persistence to `jobs.json` and marking orphaned `running` jobs as `interrupted` on restart.
- [ ] **Step 2: Run `uv run pytest tests/web/test_job_manager.py -v` and verify FAIL**
- [ ] **Step 3: Implement `job_manager.py`**
- [ ] **Step 4: Run `uv run pytest tests/web/test_job_manager.py -v` and verify PASS**

---

### Task 5: FastAPI Server & `ltx-2-mlx-ui` CLI Entrypoint

**Files:**
- Create: `packages/ltx-web-mlx/src/ltx_web_mlx/server.py`
- Create: `packages/ltx-web-mlx/src/ltx_web_mlx/cli.py`
- Test: `tests/web/test_api.py`

**Interfaces:**
- Consumes: `schemas`, `command_builder`, `model_scanner`, `media_service`, `training_service`, `job_manager`.
- Produces: `create_app(repo_root: Path | None = None, data_dir: Path | None = None, static_dir: Path | None = None) -> FastAPI`, `cli.main()`.

- [ ] **Step 1: Write failing API tests (`tests/web/test_api.py`)**
  - Test `GET /api/system/info`, `GET /api/models`, `POST /api/models/inspect`, `POST /api/jobs/preview-command`, `POST /api/jobs` + `GET /api/jobs` + `DELETE /api/jobs/{id}`, `POST /api/media/upload` + `GET /api/media/file` (including Range header & traversal block), `GET /api/training/configs`.
- [ ] **Step 2: Run `uv run pytest tests/web/test_api.py -v` and verify FAIL**
- [ ] **Step 3: Implement `server.py` and `cli.py`**
- [ ] **Step 4: Run `uv run pytest tests/web/ -v` and verify ALL backend tests PASS**

---

### Task 6: Frontend Scaffold, Apple Design System & Shared Components

**Files:**
- Create: `frontend/package.json`, `frontend/tsconfig.json`, `frontend/vite.config.ts`, `frontend/index.html`
- Create: `frontend/src/index.css`, `frontend/src/main.tsx`, `frontend/src/types.ts`
- Create: `frontend/src/api/client.ts`
- Create: `frontend/src/store/studio.tsx`
- Create: `frontend/src/components/Sidebar.tsx`
- Create: `frontend/src/components/TopBar.tsx`
- Create: `frontend/src/components/JobDrawer.tsx`
- Create: `frontend/src/components/MediaInput.tsx`
- Create: `frontend/src/components/ImageAnchorsEditor.tsx`
- Create: `frontend/src/components/SegmentsEditor.tsx`
- Create: `frontend/src/components/ResultPanel.tsx`
- Create: `frontend/src/components/CliPreviewCard.tsx`
- Create: `frontend/src/components/CollapsibleCard.tsx`

**Interfaces:**
- Consumes: Backend REST & SSE API at `/api/*`.
- Produces: Reusable Apple-native Light/Dark themed shell, global `useStudio()` context (theme, models, activeModel, jobs, activeJobId, recallPayload, submitJob, cancelJob), and shared form/preview widgets.

- [ ] **Step 1: Initialize `frontend/` with Bun (`react`, `react-dom`, `lucide-react`, `vite`, `@vitejs/plugin-react`, `tailwindcss`, `@tailwindcss/vite`, `typescript`, `@types/react`, `@types/react-dom`)**
- [ ] **Step 2: Configure `vite.config.ts` (dev proxy `/api` → `http://127.0.0.1:7860`, build outDir `../packages/ltx-web-mlx/src/ltx_web_mlx/static`) and Apple-native Light/Dark CSS tokens in `src/index.css`**
- [ ] **Step 3: Implement typed API client, Studio context store, and shared UI components**
- [ ] **Step 4: Run `bun run typecheck` and verify zero TypeScript errors**

---

### Task 7: Core Workspaces (Create, Edit & Audio, Control & HDR)

**Files:**
- Create: `frontend/src/workspaces/CreateWorkspace.tsx`
- Create: `frontend/src/workspaces/EditAudioWorkspace.tsx`
- Create: `frontend/src/workspaces/ControlHdrWorkspace.tsx`

**Interfaces:**
- Consumes: `useStudio()`, shared components (`MediaInput`, `ImageAnchorsEditor`, `SegmentsEditor`, `CollapsibleCard`, `ResultPanel`, `CliPreviewCard`).
- Produces: Complete interactive forms for `generate` (5 modes + `enhance`), `a2v`/`retake`/`extend`/`lipdub`, and `ic-lora`/`hdr-ic-lora`/`demosaic`/`add-mosaic`, with live model-version adaptation (2.3 vs 2.5), maturity badges, live CLI preview, and parameter recall hydration.

- [ ] **Step 1: Implement `CreateWorkspace.tsx`**
- [ ] **Step 2: Implement `EditAudioWorkspace.tsx`**
- [ ] **Step 3: Implement `ControlHdrWorkspace.tsx`**
- [ ] **Step 4: Run `bun run typecheck` and verify zero errors**

---

### Task 8: Train, Library & Models Workspaces + Production Build & E2E Smoke Verification

**Files:**
- Create: `frontend/src/workspaces/TrainWorkspace.tsx`
- Create: `frontend/src/workspaces/LibraryWorkspace.tsx`
- Create: `frontend/src/workspaces/ModelsWorkspace.tsx`
- Create: `frontend/src/App.tsx`

**Interfaces:**
- Consumes: `useStudio()`, `api/client.ts`, all 6 workspaces.
- Produces: Complete SPA built into `packages/ltx-web-mlx/src/ltx_web_mlx/static/` and served by `ltx-2-mlx-ui`.

- [ ] **Step 1: Implement `TrainWorkspace.tsx` (3-step `slice` → `preprocess` → `train` + YAML template editor + live loss/step view)**
- [ ] **Step 2: Implement `LibraryWorkspace.tsx` (video/media gallery, inline player, Reuse Parameters, download, delete)**
- [ ] **Step 3: Implement `ModelsWorkspace.tsx` (discovered packs, 2.3/2.5 capabilities, file list, inspect/bookmark local path or HF repo, host hardware/extras overview)**
- [ ] **Step 4: Wire `frontend/src/App.tsx` and run `bun run typecheck && bun run build`**
- [ ] **Step 5: Run full verification: `uv run pytest tests/web/ -v`, `uv run ruff check packages/ltx-web-mlx tests/web`, and live FastAPI static/API smoke test**
