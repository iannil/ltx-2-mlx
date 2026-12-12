"""Local & HuggingFace cache model pack scanner for LTX-2.3 and LTX-2.5."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from ltx_web_mlx.schemas import ModelCapabilities, ModelPackInfo


def _capabilities_for_version(version: Literal["2.5", "2.3", "unknown"]) -> ModelCapabilities:
    if version == "2.5":
        return ModelCapabilities(
            supports_dfr=True,
            supports_hdr=True,
            supports_auto_duration=True,
            supports_diffusion_vae=True,
            supports_enhance=False,
            supports_teacache=False,
            supports_lipdub=False,
        )
    if version == "2.3":
        return ModelCapabilities(
            supports_dfr=False,
            supports_hdr=False,
            supports_auto_duration=False,
            supports_diffusion_vae=False,
            supports_enhance=True,
            supports_teacache=True,
            supports_lipdub=True,
        )
    # Unknown (e.g. un-downloaded HF repo): allow everything and let CLI validate.
    return ModelCapabilities(
        supports_dfr=True,
        supports_hdr=True,
        supports_auto_duration=True,
        supports_diffusion_vae=True,
        supports_enhance=True,
        supports_teacache=True,
        supports_lipdub=True,
    )


def _detect_quantization(pack_dir: Path, name: str) -> str:
    qcfg = pack_dir / "quantize_config.json"
    if qcfg.is_file():
        try:
            data = json.loads(qcfg.read_text(encoding="utf-8"))
            bits = data.get("bits") or data.get("quantization", {}).get("bits")
            if bits in (4, 8):
                return f"q{bits}"
        except Exception:
            pass
    lower = name.lower()
    if "q4" in lower or "4bit" in lower or "int4" in lower:
        return "q4"
    if "q8" in lower or "8bit" in lower or "int8" in lower:
        return "q8"
    if "bf16" in lower:
        return "bf16"
    return "bf16" if (pack_dir / "split_model.json").is_file() else "unknown"


def _embedded_config_is_25(pack_dir: Path) -> bool:
    for cfg_name in ("embedded_config.json", "config.json"):
        cfg_path = pack_dir / cfg_name
        if not cfg_path.is_file():
            continue
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        transformer_cfg = data.get("transformer", data) if isinstance(data, dict) else {}
        if isinstance(transformer_cfg, dict) and transformer_cfg.get("ff_bias") is False:
            return True
    return False


def _detect_version(pack_dir: Path, name: str) -> Literal["2.5", "2.3", "unknown"]:
    if (pack_dir / "duration_head.safetensors").is_file() or _embedded_config_is_25(pack_dir):
        return "2.5"
    lower = name.lower()
    if "2.5" in lower or "2_5" in lower:
        return "2.5"
    if "2.3" in lower or "2_3" in lower or (pack_dir / "split_model.json").is_file():
        return "2.3"
    return "unknown"


def _is_model_pack_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    markers = ("split_model.json", "embedded_config.json", "transformer-distilled.safetensors", "transformer-dev.safetensors")
    return any((path / m).is_file() for m in markers)


class ModelScanner:
    """Discovers and inspects LTX-2.3 / LTX-2.5 MLX model packs."""

    def __init__(
        self,
        repo_root: Path,
        data_dir: Path,
        hf_cache_dir: Path | None = None,
    ) -> None:
        self.repo_root = repo_root
        self.data_dir = data_dir
        self.hf_cache_dir = hf_cache_dir if hf_cache_dir is not None else Path.home() / ".cache" / "huggingface" / "hub"
        self._bookmarks_file = self.data_dir / "models.json"

    def _load_bookmarks(self) -> list[str]:
        if not self._bookmarks_file.is_file():
            return []
        try:
            data = json.loads(self._bookmarks_file.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [str(x) for x in data if isinstance(x, str)]
        except Exception:
            pass
        return []

    def _save_bookmark(self, path_or_repo: str) -> None:
        bookmarks = self._load_bookmarks()
        if path_or_repo not in bookmarks:
            bookmarks.append(path_or_repo)
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self._bookmarks_file.write_text(json.dumps(bookmarks, indent=2), encoding="utf-8")

    def inspect_model(self, path_or_repo: str, save: bool = False, display_name: str | None = None) -> ModelPackInfo:
        candidate = Path(path_or_repo).expanduser()
        if candidate.is_dir():
            resolved = candidate.resolve()
            effective_name = display_name or resolved.name
            safetensors = sorted(p.name for p in resolved.glob("*.safetensors"))
            total_bytes = sum(p.stat().st_size for p in resolved.iterdir() if p.is_file())
            version = _detect_version(resolved, effective_name)
            quant = _detect_quantization(resolved, effective_name)
            info = ModelPackInfo(
                id=str(resolved),
                name=effective_name,
                path=str(resolved),
                source="bookmark" if save else "local",
                version=version,
                quantization=quant,
                size_gb=round(total_bytes / (1024**3), 2),
                file_count=len(safetensors),
                files=safetensors,
                capabilities=_capabilities_for_version(version),
            )
        else:
            lower = path_or_repo.lower()
            version: Literal["2.5", "2.3", "unknown"] = (
                "2.5" if "2.5" in lower else "2.3" if "2.3" in lower else "unknown"
            )
            quant = "q4" if "q4" in lower else "q8" if "q8" in lower else "bf16" if "bf16" in lower else "unknown"
            info = ModelPackInfo(
                id=path_or_repo,
                name=path_or_repo.split("/")[-1],
                path=path_or_repo,
                source="remote",
                version=version,
                quantization=quant,
                size_gb=0.0,
                file_count=0,
                files=[],
                capabilities=_capabilities_for_version(version),
            )

        if save:
            self._save_bookmark(info.path)
        return info

    def list_models(self) -> list[ModelPackInfo]:
        seen: dict[str, ModelPackInfo] = {}

        # 1. Workspace models/ directory
        models_dir = self.repo_root / "models"
        if models_dir.is_dir():
            for child in sorted(models_dir.iterdir()):
                if _is_model_pack_dir(child):
                    info = self.inspect_model(str(child))
                    seen[info.path] = info

        # 2. HuggingFace local cache
        if self.hf_cache_dir.is_dir():
            for repo_dir in sorted(self.hf_cache_dir.glob("models--*")):
                snaps = repo_dir / "snapshots"
                if not snaps.is_dir():
                    continue
                for snap in sorted(snaps.iterdir(), reverse=True):
                    if _is_model_pack_dir(snap):
                        repo_name = repo_dir.name.removeprefix("models--").replace("--", "/")
                        info = self.inspect_model(str(snap), display_name=repo_name)
                        info.source = "hf_cache"
                        seen[info.path] = info
                        break

        # 3. User bookmarks
        for item in self._load_bookmarks():
            if item not in seen:
                info = self.inspect_model(item)
                if info.source == "local":
                    info.source = "bookmark"
                seen[info.path] = info

        return list(seen.values())
