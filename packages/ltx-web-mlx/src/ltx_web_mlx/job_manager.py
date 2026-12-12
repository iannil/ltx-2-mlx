"""Serial subprocess JobManager with SSE streaming, progress parsing, and JSON persistence."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import signal
from collections import deque
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from ltx_web_mlx.command_builder import BuiltCommand
from ltx_web_mlx.schemas import JobKind, JobProgress, JobRecord, JobRequest, JobStatus

_RE_STEP_SLASH = re.compile(r"(?:step|iter|frame)\s*[=:]?\s*(\d+)\s*/\s*(\d+)", re.IGNORECASE)
_RE_PERCENT = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
_RE_LOSS = re.compile(r"loss\s*[=:]\s*([0-9]*\.?[0-9]+(?:e[+-]?\d+)?)", re.IGNORECASE)
_RE_LR = re.compile(r"\blr\s*[=:]\s*([0-9]*\.?[0-9]+(?:e[+-]?\d+)?)", re.IGNORECASE)
_RE_MEM = re.compile(r"(?:peak|mem|ram|metal)[^0-9]*([0-9]+\.?[0-9]*)\s*GB", re.IGNORECASE)
_RE_STAGE = re.compile(r"(Stage\s*[12]|Encoding|Decoding|Upsampl\w+|Training|Preprocessing|Slicing)", re.IGNORECASE)


def parse_progress_line(line: str, current: JobProgress) -> JobProgress | None:
    """Extract step/percent/loss/stage telemetry from a CLI log line."""
    changed = False
    updated = current.model_copy()

    m_stage = _RE_STAGE.search(line)
    if m_stage:
        updated.stage = m_stage.group(1)
        changed = True

    m_step = _RE_STEP_SLASH.search(line)
    if m_step:
        step, total = int(m_step.group(1)), int(m_step.group(2))
        if total > 0:
            updated.step = step
            updated.total_steps = total
            updated.percent = min(99.0, round(step / total * 100.0, 1))
            changed = True

    m_pct = _RE_PERCENT.search(line)
    if m_pct and not m_step:
        pct = float(m_pct.group(1))
        if 0.0 <= pct <= 100.0:
            updated.percent = min(99.0, round(pct, 1))
            changed = True

    m_loss = _RE_LOSS.search(line)
    if m_loss:
        updated.loss = float(m_loss.group(1))
        changed = True

    m_lr = _RE_LR.search(line)
    if m_lr:
        updated.lr = float(m_lr.group(1))
        changed = True

    m_mem = _RE_MEM.search(line)
    if m_mem:
        updated.peak_memory_gb = float(m_mem.group(1))
        changed = True

    if changed:
        updated.message = line.strip()[:160]
        return updated
    return None


def extract_error_hint(logs: list[str]) -> str | None:
    """Turn common CLI stderr failures into actionable user-facing hints."""
    joined = "\n".join(logs[-60:])
    lower = joined.lower()
    if "401" in lower or "403" in lower or "gated repo" in lower or ("gated" in lower and "huggingface" in lower):
        return "HuggingFace Gated Repo access required: accept the license on HuggingFace and run `huggingface-cli login`."
    if "no module named 'openexr'" in lower or "extra hdr" in lower:
        return "Missing HDR EXR dependency: run `uv sync --extra hdr` and ensure ffmpeg supports `libx265`."
    if "no module named 'onnxruntime'" in lower or ("demosaic" in lower and "onnx" in lower):
        return "Missing ONNX demosaic dependency: run `uv sync --extra demosaic`."
    if "no module named 'ltx_trainer" in lower:
        return "Missing trainer dependency: run `uv sync --extra trainer`."
    if "out of memory" in lower or "oom" in lower or ("metal" in lower and "memory" in lower):
        return "Unified memory exhausted: enable Low RAM (--low-ram) or spatial/temporal tiling (--tile-spatial / --tile-frames)."
    if "filenotfounderror" in lower or "no such file or directory" in lower:
        for line in reversed(logs[-30:]):
            if "not found" in line.lower() or "no such file" in line.lower():
                return f"File not found: {line.strip()[:180]}"
    for line in reversed(logs[-25:]):
        s = line.strip()
        if s and ("error:" in s.lower() or "exception" in s.lower() or "valueerror" in s.lower()):
            return s[:220]
    for line in reversed(logs[-10:]):
        if line.strip():
            return line.strip()[:220]
    return None


class JobManager:
    """Manages a serial FIFO queue of isolated ltx-2-mlx subprocess jobs."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir.resolve()
        self.logs_dir = self.data_dir / "logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self._store_path = self.data_dir / "jobs.json"

        self._jobs: dict[str, JobRecord] = {}
        self._order: list[str] = []
        self._commands: dict[str, BuiltCommand] = {}
        self._log_buffers: dict[str, deque[str]] = {}
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._worker_task: asyncio.Task[None] | None = None
        self._active_job_id: str | None = None
        self._active_proc: asyncio.subprocess.Process | None = None
        self._cancel_requested: set[str] = set()

        self._load_store()

    def _load_store(self) -> None:
        if not self._store_path.is_file():
            return
        try:
            raw = json.loads(self._store_path.read_text(encoding="utf-8"))
            dirty = False
            for item in raw:
                rec = JobRecord.model_validate(item)
                if rec.status in (JobStatus.QUEUED, JobStatus.RUNNING):
                    rec.status = JobStatus.INTERRUPTED
                    rec.finished_at = datetime.now(UTC).isoformat()
                    rec.error_summary = "服务重启导致任务中断。"
                    dirty = True
                self._jobs[rec.id] = rec
                self._order.append(rec.id)
            if dirty:
                self._save_store()
        except Exception:
            pass

    def _save_store(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        payload = [self._jobs[jid].model_dump(mode="json") for jid in self._order if jid in self._jobs]
        tmp = self._store_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._store_path)

    async def start(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker_loop(), name="ltx-web-job-worker")

    async def stop(self) -> None:
        if self._active_job_id:
            await self.cancel(self._active_job_id)
        if self._worker_task and not self._worker_task.done():
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task

    def _emit(self, job_id: str, event: str, data: dict[str, Any]) -> None:
        for q in list(self._subscribers.get(job_id, [])):
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait({"event": event, "data": data})

    def enqueue(self, req: JobRequest, built: BuiltCommand) -> JobRecord:
        job_id = uuid4().hex[:12]
        label = req.label or self._default_label(req)
        rec = JobRecord(
            id=job_id,
            kind=JobKind(req.params.kind),
            status=JobStatus.QUEUED,
            label=label,
            params=req.params.model_dump(mode="json"),
            display_command=built.display_command,
            output_path=built.output_path,
            stepwise_dir=built.stepwise_dir,
        )
        self._jobs[job_id] = rec
        self._order.insert(0, job_id)
        self._commands[job_id] = built
        self._log_buffers[job_id] = deque(maxlen=500)
        self._save_store()
        self._queue.put_nowait(job_id)
        return rec

    @staticmethod
    def _default_label(req: JobRequest) -> str:
        p = req.params
        prompt = getattr(p, "prompt", None)
        if prompt:
            snippet = prompt.strip().replace("\n", " ")[:48]
            return f"{p.kind}: {snippet}"
        return f"{p.kind}"

    def list_jobs(
        self,
        kind: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[JobRecord]:
        out: list[JobRecord] = []
        for jid in self._order:
            rec = self._jobs.get(jid)
            if not rec:
                continue
            if kind and rec.kind != kind:
                continue
            if status and rec.status != status:
                continue
            out.append(rec)
            if len(out) >= limit:
                break
        return out

    def get_job(self, job_id: str) -> JobRecord | None:
        return self._jobs.get(job_id)

    def get_logs(self, job_id: str, tail: int = 200) -> list[str]:
        buf = self._log_buffers.get(job_id)
        if buf is not None:
            return list(buf)[-tail:]
        log_file = self.logs_dir / f"{job_id}.log"
        if log_file.is_file():
            lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
            return lines[-tail:]
        return []

    def known_media_paths(self) -> set[Path]:
        paths: set[Path] = set()
        for rec in self._jobs.values():
            if rec.output_path:
                paths.add(Path(rec.output_path))
            for prev in rec.stepwise_previews:
                paths.add(Path(prev))
            for key in ("video", "audio", "reference_video", "video_conditioning", "input"):
                val = rec.params.get(key)
                if isinstance(val, str) and val:
                    paths.add(Path(val))
            imgs = rec.params.get("images")
            if isinstance(imgs, list):
                for item in imgs:
                    if isinstance(item, dict) and isinstance(item.get("path"), str):
                        paths.add(Path(item["path"]))
        return paths

    async def cancel(self, job_id: str) -> JobRecord:
        rec = self._jobs.get(job_id)
        if not rec:
            raise KeyError(job_id)
        if rec.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.INTERRUPTED):
            return rec

        self._cancel_requested.add(job_id)
        if rec.status == JobStatus.QUEUED:
            rec.status = JobStatus.CANCELLED
            rec.finished_at = datetime.now(UTC).isoformat()
            self._save_store()
            self._emit(job_id, "status", rec.model_dump(mode="json"))
            self._emit(job_id, "done", {"status": rec.status})
            return rec

        if self._active_job_id == job_id and self._active_proc and self._active_proc.returncode is None:
            await self._terminate_process_group(self._active_proc)
        return rec

    @staticmethod
    async def _terminate_process_group(proc: asyncio.subprocess.Process) -> None:
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except Exception:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)

    def delete(self, job_id: str, delete_files: bool = False) -> bool:
        rec = self._jobs.get(job_id)
        if not rec:
            return False
        if rec.status == JobStatus.RUNNING:
            raise RuntimeError("Cannot delete a running job; cancel it first.")
        if delete_files and rec.output_path:
            p = Path(rec.output_path)
            if p.is_file():
                with contextlib.suppress(OSError):
                    p.unlink()
        self._jobs.pop(job_id, None)
        if job_id in self._order:
            self._order.remove(job_id)
        self._commands.pop(job_id, None)
        self._log_buffers.pop(job_id, None)
        log_file = self.logs_dir / f"{job_id}.log"
        if log_file.is_file():
            with contextlib.suppress(OSError):
                log_file.unlink()
        self._save_store()
        return True

    async def subscribe(self, job_id: str) -> AsyncIterator[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        self._subscribers.setdefault(job_id, []).append(q)
        try:
            rec = self._jobs.get(job_id)
            if rec:
                yield {"event": "status", "data": rec.model_dump(mode="json")}
                if rec.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.INTERRUPTED):
                    yield {"event": "done", "data": {"status": rec.status}}
                    return
            while True:
                msg = await q.get()
                yield msg
                if msg.get("event") == "done":
                    break
        finally:
            subs = self._subscribers.get(job_id, [])
            if q in subs:
                subs.remove(q)

    async def _worker_loop(self) -> None:
        while True:
            job_id = await self._queue.get()
            try:
                rec = self._jobs.get(job_id)
                built = self._commands.get(job_id)
                if not rec or not built or rec.status == JobStatus.CANCELLED or job_id in self._cancel_requested:
                    continue
                await self._run_job(rec, built)
            finally:
                self._queue.task_done()

    async def _watch_stepwise(self, rec: JobRecord, stop_event: asyncio.Event) -> None:
        if not rec.stepwise_dir:
            return
        sdir = Path(rec.stepwise_dir)
        seen: set[str] = set(rec.stepwise_previews)
        while not stop_event.is_set():
            if sdir.is_dir():
                for f in sorted(sdir.glob("*.webp")):
                    fstr = str(f.resolve())
                    if fstr not in seen:
                        seen.add(fstr)
                        rec.stepwise_previews.append(fstr)
                        self._emit(rec.id, "preview", {"path": fstr, "previews": list(rec.stepwise_previews)})
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop_event.wait(), timeout=0.5)

    async def _run_job(self, rec: JobRecord, built: BuiltCommand) -> None:
        self._active_job_id = rec.id
        rec.status = JobStatus.RUNNING
        rec.started_at = datetime.now(UTC).isoformat()
        rec.progress = JobProgress(percent=1.0, stage="Starting", message="Launching subprocess...")
        self._save_store()
        self._emit(rec.id, "status", rec.model_dump(mode="json"))

        log_path = self.logs_dir / f"{rec.id}.log"
        buf = self._log_buffers.setdefault(rec.id, deque(maxlen=500))
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env.update(built.env_overrides)

        stop_watch = asyncio.Event()
        watch_task = asyncio.create_task(self._watch_stepwise(rec, stop_watch))

        try:
            proc = await asyncio.create_subprocess_exec(
                *built.argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            self._active_proc = proc

            with log_path.open("w", encoding="utf-8") as log_fp:
                assert proc.stdout is not None
                while True:
                    raw = await proc.stdout.readline()
                    if not raw:
                        break
                    line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                    if not line:
                        continue
                    buf.append(line)
                    log_fp.write(line + "\n")
                    log_fp.flush()
                    self._emit(rec.id, "log", {"line": line})

                    updated = parse_progress_line(line, rec.progress)
                    if updated is not None:
                        rec.progress = updated
                        self._emit(rec.id, "progress", updated.model_dump(mode="json"))

            rc = await proc.wait()
            rec.exit_code = rc

            if rec.id in self._cancel_requested:
                rec.status = JobStatus.CANCELLED
            elif rc == 0:
                rec.status = JobStatus.COMPLETED
                rec.progress.percent = 100.0
                rec.progress.stage = "Done"
                if rec.kind == JobKind.ENHANCE and buf:
                    rec.enhanced_prompt = "\n".join(buf).strip()
            else:
                rec.status = JobStatus.FAILED
                rec.error_summary = extract_error_hint(list(buf)) or f"Process exited with code {rc}."
        except Exception as exc:
            rec.status = JobStatus.FAILED
            rec.error_summary = str(exc)
        finally:
            stop_watch.set()
            with contextlib.suppress(Exception):
                await watch_task
            # Final stepwise scan
            if rec.stepwise_dir and Path(rec.stepwise_dir).is_dir():
                for f in sorted(Path(rec.stepwise_dir).glob("*.webp")):
                    fstr = str(f.resolve())
                    if fstr not in rec.stepwise_previews:
                        rec.stepwise_previews.append(fstr)
            rec.finished_at = datetime.now(UTC).isoformat()
            self._active_proc = None
            self._active_job_id = None
            self._cancel_requested.discard(rec.id)
            self._save_store()
            self._emit(rec.id, "status", rec.model_dump(mode="json"))
            self._emit(rec.id, "done", {"status": rec.status})
