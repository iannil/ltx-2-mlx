"""Unit tests for serial subprocess JobManager, cancellation, previews, and persistence."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from ltx_web_mlx.command_builder import BuiltCommand
from ltx_web_mlx.job_manager import JobManager, extract_error_hint, parse_progress_line
from ltx_web_mlx.schemas import JobProgress, JobRequest, JobStatus


def test_parse_progress_line_and_error_hints() -> None:
    p = JobProgress()
    p2 = parse_progress_line("Stage 1: Step 3/8 loss=0.142 lr=0.0001 peak 14.2 GB", p)
    assert p2 is not None
    assert p2.stage == "Stage 1"
    assert p2.step == 3 and p2.total_steps == 8
    assert p2.percent == 37.5
    assert p2.loss == 0.142
    assert p2.peak_memory_gb == 14.2

    hint = extract_error_hint(["HTTPError: 403 Forbidden for gated repo on huggingface"])
    assert hint is not None and "HuggingFace" in hint


def test_job_manager_runs_serially_captures_preview_and_persists(tmp_path: Path) -> None:
    async def _run() -> None:
        mgr = JobManager(tmp_path)
        await mgr.start()
        try:
            preview_dir = tmp_path / "previews" / "p1"
            out_file = tmp_path / "out.mp4"
            script = (
                "import pathlib, time; "
                "print('Stage 1: Step 1/2', flush=True); "
                f"d = pathlib.Path({str(preview_dir)!r}); d.mkdir(parents=True, exist_ok=True); "
                "(d / 'step_001.webp').write_bytes(b'RIFF'); "
                "time.sleep(0.1); "
                "print('Stage 2: Step 2/2', flush=True); "
                f"pathlib.Path({str(out_file)!r}).write_bytes(b'mp4data')"
            )
            req = JobRequest(params={"kind": "generate", "model": "m", "prompt": "fox"})
            built = BuiltCommand(
                argv=[sys.executable, "-c", script],
                display_command="dummy",
                output_path=str(out_file),
                stepwise_dir=str(preview_dir),
            )
            rec = mgr.enqueue(req, built)
            events: list[dict] = []
            async for ev in mgr.subscribe(rec.id):
                events.append(ev)

            final = mgr.get_job(rec.id)
            assert final is not None
            assert final.status == JobStatus.COMPLETED
            assert final.progress.percent == 100.0
            assert len(final.stepwise_previews) == 1
            assert any(e["event"] == "done" for e in events)
        finally:
            await mgr.stop()

        # Reload from disk and verify persistence
        mgr2 = JobManager(tmp_path)
        jobs = mgr2.list_jobs()
        assert len(jobs) == 1
        assert jobs[0].status == JobStatus.COMPLETED

    asyncio.run(_run())


def test_job_manager_cancels_running_subprocess(tmp_path: Path) -> None:
    async def _run() -> None:
        mgr = JobManager(tmp_path)
        await mgr.start()
        try:
            req = JobRequest(params={"kind": "train", "config": "lora.yaml"})
            built = BuiltCommand(
                argv=[sys.executable, "-c", "import time; print('Training step 1/100', flush=True); time.sleep(30)"],
                display_command="dummy-train",
            )
            rec = mgr.enqueue(req, built)
            # Wait until running
            for _ in range(50):
                cur = mgr.get_job(rec.id)
                if cur and cur.status == JobStatus.RUNNING:
                    break
                await asyncio.sleep(0.05)

            await mgr.cancel(rec.id)
            for _ in range(50):
                cur = mgr.get_job(rec.id)
                if cur and cur.status == JobStatus.CANCELLED:
                    break
                await asyncio.sleep(0.05)

            final = mgr.get_job(rec.id)
            assert final is not None
            assert final.status == JobStatus.CANCELLED
        finally:
            await mgr.stop()

    asyncio.run(_run())
