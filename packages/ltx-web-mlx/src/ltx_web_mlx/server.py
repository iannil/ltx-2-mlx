"""FastAPI server for LTX-2 MLX Web Studio."""

from __future__ import annotations

import importlib.util
import json
import platform
import shutil
import subprocess
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ltx_web_mlx.command_builder import CommandValidationError, build_command
from ltx_web_mlx.job_manager import JobManager
from ltx_web_mlx.media_service import MediaService
from ltx_web_mlx.model_scanner import ModelScanner
from ltx_web_mlx.schemas import CommandPreviewResponse, JobRequest
from ltx_web_mlx.training_service import TrainingConfigService


class ModelInspectPayload(BaseModel):
    path_or_repo: str
    save: bool = False


class MediaProbePayload(BaseModel):
    path: str


class SaveTrainingConfigPayload(BaseModel):
    yaml_text: str


def _detect_repo_root() -> Path:
    cwd = Path.cwd().resolve()
    if (cwd / "packages" / "ltx-pipelines-mlx").is_dir():
        return cwd
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "packages" / "ltx-pipelines-mlx").is_dir():
            return parent
    return cwd


def _host_system_info(repo_root: Path, data_dir: Path) -> dict[str, Any]:
    mem_gb: float | None = None
    chip = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        try:
            raw_mem = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip()
            mem_gb = round(int(raw_mem) / (1024**3), 1)
        except Exception:
            pass
        try:
            brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=2).strip()
            if brand:
                chip = brand
        except Exception:
            pass

    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "chip": chip,
        "memory_gb": mem_gb,
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "ffprobe": shutil.which("ffprobe") is not None,
        "extras": {
            "trainer": importlib.util.find_spec("ltx_trainer_mlx") is not None,
            "hdr": importlib.util.find_spec("OpenEXR") is not None,
            "demosaic_onnx": importlib.util.find_spec("onnxruntime") is not None,
        },
        "repo_root": str(repo_root),
        "data_dir": str(data_dir),
    }


def create_app(
    repo_root: Path | None = None,
    data_dir: Path | None = None,
    static_dir: Path | None = None,
    executable: list[str] | None = None,
) -> FastAPI:
    root = (repo_root or _detect_repo_root()).resolve()
    ddir = (data_dir or (root / "outputs" / "web_studio")).resolve()
    ddir.mkdir(parents=True, exist_ok=True)
    sdir = static_dir or (Path(__file__).resolve().parent / "static")

    scanner = ModelScanner(repo_root=root, data_dir=ddir)
    media = MediaService(repo_root=root, data_dir=ddir)
    training = TrainingConfigService(repo_root=root, data_dir=ddir)
    jobs = JobManager(data_dir=ddir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await jobs.start()
        try:
            yield
        finally:
            await jobs.stop()

    app = FastAPI(title="LTX-2 MLX Web Studio", version="0.18.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
            "http://127.0.0.1:7860",
            "http://localhost:7860",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _resolve_model_version(req: JobRequest) -> str | None:
        model_val = getattr(req.params, "model", None)
        if not model_val:
            return None
        info = scanner.inspect_model(model_val, save=False)
        return None if info.version == "unknown" else info.version

    @app.get("/api/system/info")
    def get_system_info() -> dict[str, Any]:
        return _host_system_info(root, ddir)

    @app.get("/api/models")
    def list_models() -> dict[str, Any]:
        return {"models": [m.model_dump(mode="json") for m in scanner.list_models()]}

    @app.post("/api/models/inspect")
    def inspect_model(payload: ModelInspectPayload) -> dict[str, Any]:
        info = scanner.inspect_model(payload.path_or_repo, save=payload.save)
        return {"model": info.model_dump(mode="json")}

    @app.post("/api/media/upload")
    async def upload_media(file: Annotated[UploadFile, File(...)]) -> dict[str, Any]:
        content = await file.read()
        dest, probe = media.save_upload(file.filename or "upload.bin", content)
        return {
            "path": str(dest),
            "url": f"/api/media/file?path={dest}",
            "probe": probe.model_dump(mode="json"),
        }

    @app.post("/api/media/probe")
    def probe_media(payload: MediaProbePayload) -> dict[str, Any]:
        probe = media.probe_file(payload.path)
        return {"probe": probe.model_dump(mode="json")}

    @app.get("/api/media/file")
    def get_media_file(path: str = Query(..., min_length=1)) -> FileResponse:
        try:
            resolved = media.resolve_allowed_file(path, allowed_extra=jobs.known_media_paths())
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(path=str(resolved), media_type=media.guess_media_type(resolved), filename=resolved.name)

    @app.post("/api/jobs/preview-command", response_model=CommandPreviewResponse)
    def preview_command(req: JobRequest) -> CommandPreviewResponse:
        try:
            ver = _resolve_model_version(req)
            built = build_command(req, ddir, model_version=ver, executable=executable)
            return CommandPreviewResponse(
                valid=True,
                command=built.display_command,
                argv=built.argv,
                env_overrides=built.env_overrides,
                output_path=built.output_path,
                warnings=built.warnings,
            )
        except CommandValidationError as exc:
            return CommandPreviewResponse(valid=False, errors=exc.errors)

    @app.post("/api/jobs", status_code=201)
    def create_job(req: JobRequest) -> dict[str, Any]:
        try:
            ver = _resolve_model_version(req)
            built = build_command(req, ddir, model_version=ver, executable=executable)
        except CommandValidationError as exc:
            raise HTTPException(status_code=422, detail={"errors": exc.errors}) from exc
        rec = jobs.enqueue(req, built)
        return {"job": rec.model_dump(mode="json"), "warnings": built.warnings}

    @app.get("/api/jobs")
    def list_jobs(
        kind: str | None = None,
        status: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        return {"jobs": [j.model_dump(mode="json") for j in jobs.list_jobs(kind=kind, status=status, limit=limit)]}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str, tail: int = Query(default=200, ge=1, le=2000)) -> dict[str, Any]:
        rec = jobs.get_job(job_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"job": rec.model_dump(mode="json"), "logs": jobs.get_logs(job_id, tail=tail)}

    @app.post("/api/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str) -> dict[str, Any]:
        try:
            rec = await jobs.cancel(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Job not found") from exc
        return {"job": rec.model_dump(mode="json")}

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str, delete_files: bool = False) -> dict[str, Any]:
        try:
            ok = jobs.delete(job_id, delete_files=delete_files)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not ok:
            raise HTTPException(status_code=404, detail="Job not found")
        return {"deleted": True}

    @app.get("/api/jobs/{job_id}/events")
    async def stream_job_events(job_id: str) -> StreamingResponse:
        if not jobs.get_job(job_id):
            raise HTTPException(status_code=404, detail="Job not found")

        async def _event_gen() -> AsyncIterator[str]:
            async for item in jobs.subscribe(job_id):
                ev = item["event"]
                data = json.dumps(item["data"], ensure_ascii=False)
                yield f"event: {ev}\ndata: {data}\n\n"

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/training/configs")
    def list_training_configs() -> dict[str, Any]:
        return {"configs": training.list_configs()}

    @app.get("/api/training/configs/{name}")
    def read_training_config(name: str) -> dict[str, Any]:
        try:
            return training.read_config(name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.put("/api/training/configs/{name}")
    def save_training_config(name: str, payload: SaveTrainingConfigPayload) -> dict[str, Any]:
        try:
            return training.save_config(name, payload.yaml_text)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Serve built frontend SPA when available
    if sdir.is_dir() and (sdir / "index.html").is_file():
        assets_dir = sdir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa_fallback(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found")
            candidate = (sdir / full_path).resolve()
            if full_path and candidate.is_file():
                try:
                    candidate.relative_to(sdir.resolve())
                    return FileResponse(str(candidate))
                except ValueError:
                    pass
            return FileResponse(str(sdir / "index.html"))
    else:

        @app.get("/", include_in_schema=False)
        def no_frontend_hint() -> JSONResponse:
            return JSONResponse(
                {
                    "status": "api_only",
                    "message": "Frontend static bundle not built yet. Run `cd frontend && bun run build`.",
                }
            )

    return app
