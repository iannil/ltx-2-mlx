"""Media upload, ffprobe inspection, and path-guarded file resolution."""

from __future__ import annotations

import contextlib
import json
import mimetypes
import re
import shutil
import subprocess
from pathlib import Path
from typing import Literal
from uuid import uuid4

from ltx_web_mlx.schemas import MediaProbeResult

_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".exr"}


def _sanitize_filename(name: str) -> str:
    base = Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return cleaned or "upload.bin"


def _infer_kind(path: Path) -> Literal["video", "audio", "image", "unknown"]:
    ext = path.suffix.lower()
    if ext in _VIDEO_EXTS:
        return "video"
    if ext in _AUDIO_EXTS:
        return "audio"
    if ext in _IMAGE_EXTS:
        return "image"
    return "unknown"


def _parse_fps(rate_str: str | None) -> float | None:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return None
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return round(float(num) / d, 3) if d > 0 else None
        except ValueError:
            return None
    try:
        return round(float(rate_str), 3)
    except ValueError:
        return None


class MediaService:
    """Handles uploads, ffprobe inspection, and safe media file serving."""

    def __init__(self, repo_root: Path, data_dir: Path) -> None:
        self.repo_root = repo_root.resolve()
        self.data_dir = data_dir.resolve()
        self.uploads_dir = self.data_dir / "uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    def save_upload(self, filename: str, content: bytes) -> tuple[Path, MediaProbeResult]:
        safe = _sanitize_filename(filename)
        dest = self.uploads_dir / f"{uuid4().hex[:8]}_{safe}"
        dest.write_bytes(content)
        return dest, self.probe_file(str(dest))

    def probe_file(self, path_str: str) -> MediaProbeResult:
        p = Path(path_str).expanduser()
        if not p.is_file():
            return MediaProbeResult(exists=False, path=path_str)

        resolved = p.resolve()
        kind = _infer_kind(resolved)
        result = MediaProbeResult(
            exists=True,
            path=str(resolved),
            kind=kind,
            size_bytes=resolved.stat().st_size,
        )

        ffprobe = shutil.which("ffprobe")
        if not ffprobe or kind not in ("video", "audio", "image"):
            return result

        try:
            proc = subprocess.run(
                [ffprobe, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(resolved)],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            if proc.returncode != 0:
                return result
            data = json.loads(proc.stdout)
            streams = data.get("streams", [])
            fmt = data.get("format", {})
            dur_raw = fmt.get("duration")
            if dur_raw is not None:
                with contextlib.suppress(ValueError):
                    result.duration = round(float(dur_raw), 2)

            for s in streams:
                ctype = s.get("codec_type")
                if ctype == "video":
                    result.width = s.get("width")
                    result.height = s.get("height")
                    fps = _parse_fps(s.get("avg_frame_rate") or s.get("r_frame_rate"))
                    if fps:
                        result.fps = fps
                    nb = s.get("nb_frames")
                    if nb and str(nb).isdigit():
                        result.num_frames = int(nb)
                    elif result.duration and result.fps:
                        result.num_frames = round(result.duration * result.fps)
                    if result.num_frames:
                        result.latent_frames = max(1, (result.num_frames - 1) // 8 + 1)
                elif ctype == "audio":
                    result.has_audio = True
        except Exception:
            pass

        return result

    def resolve_allowed_file(self, path_str: str, allowed_extra: set[Path] | None = None) -> Path:
        """Resolve path only if within allowed roots or explicitly whitelisted paths."""
        if not path_str:
            raise PermissionError("Empty path is not allowed.")
        candidate = Path(path_str).expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"File not found: {path_str}")

        allowed_roots = [
            self.data_dir,
            (self.repo_root / "outputs").resolve(),
        ]
        for root in allowed_roots:
            try:
                candidate.relative_to(root)
                return candidate
            except ValueError:
                continue

        if allowed_extra and candidate in {p.resolve() for p in allowed_extra}:
            return candidate

        raise PermissionError(f"Access denied outside workspace media roots: {path_str}")

    @staticmethod
    def guess_media_type(path: Path) -> str:
        guessed, _ = mimetypes.guess_type(str(path))
        return guessed or "application/octet-stream"
