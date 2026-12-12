"""Training YAML configuration discovery, reading, and saving."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml


class TrainingConfigService:
    """Manages preset and user-saved YAML configs for ltx-trainer-mlx."""

    def __init__(self, repo_root: Path, data_dir: Path) -> None:
        self.presets_dir = repo_root / "packages" / "ltx-trainer" / "configs"
        self.user_dir = data_dir / "training_configs"
        self.user_dir.mkdir(parents=True, exist_ok=True)

    def list_configs(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        if self.presets_dir.is_dir():
            for p in sorted(self.presets_dir.glob("*.yaml")):
                items.append({"name": p.name, "path": str(p.resolve()), "source": "preset"})
        for p in sorted(self.user_dir.glob("*.yaml")):
            items.append({"name": p.name, "path": str(p.resolve()), "source": "user"})
        return items

    def _find_config(self, name: str) -> Path:
        safe = Path(name).name
        user_path = self.user_dir / safe
        if user_path.is_file():
            return user_path
        preset_path = self.presets_dir / safe
        if preset_path.is_file():
            return preset_path
        raise FileNotFoundError(f"Training config not found: {name}")

    def read_config(self, name: str) -> dict[str, Any]:
        path = self._find_config(name)
        text = path.read_text(encoding="utf-8")
        parsed = yaml.safe_load(text) or {}
        return {
            "name": path.name,
            "path": str(path.resolve()),
            "yaml_text": text,
            "parsed": parsed,
        }

    def save_config(self, name: str, yaml_text: str) -> dict[str, Any]:
        cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).name)
        if not cleaned.endswith(".yaml"):
            cleaned += ".yaml"
        parsed = yaml.safe_load(yaml_text)
        if not isinstance(parsed, dict):
            raise ValueError("Training config YAML must parse to a mapping/dictionary.")
        dest = self.user_dir / cleaned
        dest.write_text(yaml_text, encoding="utf-8")
        return {
            "name": dest.name,
            "path": str(dest.resolve()),
            "yaml_text": yaml_text,
            "parsed": parsed,
        }
