"""FastAPI integration tests for LTX-2 MLX Web Studio."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

from ltx_web_mlx.server import create_app


def test_system_models_upload_and_preview(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    data = tmp_path / "data"
    p25 = repo / "models" / "ltx-2.5-mlx-q8"
    p25.mkdir(parents=True)
    (p25 / "embedded_config.json").write_text("{}", encoding="utf-8")
    (p25 / "transformer-distilled.safetensors").write_bytes(b"0" * 512)

    presets = repo / "packages" / "ltx-trainer" / "configs"
    presets.mkdir(parents=True)
    (presets / "lora_t2v.yaml").write_text("steps: 100\n", encoding="utf-8")

    app = create_app(repo_root=repo, data_dir=data, executable=[sys.executable, "-c", "print('ok')"])
    with TestClient(app) as client:
        r = client.get("/api/system/info")
        assert r.status_code == 200
        assert "extras" in r.json()

        r = client.get("/api/models")
        assert r.status_code == 200
        models = r.json()["models"]
        assert any(m["version"] == "2.5" for m in models)

        # Preview valid command
        r = client.post(
            "/api/jobs/preview-command",
            json={
                "params": {
                    "kind": "generate",
                    "mode": "distilled",
                    "model": str(p25),
                    "prompt": "A serene ocean",
                }
            },
        )
        assert r.status_code == 200
        assert r.json()["valid"] is True
        assert "ltx-2-mlx generate --distilled" in r.json()["command"]

        # Preview invalid command (2.5 rejects enhance)
        r = client.post(
            "/api/jobs/preview-command",
            json={
                "params": {
                    "kind": "enhance",
                    "model": str(p25),
                    "prompt": "A cat",
                }
            },
        )
        assert r.status_code == 200
        assert r.json()["valid"] is False
        assert len(r.json()["errors"]) >= 1

        # Upload media & stream it back
        r = client.post("/api/media/upload", files={"file": ("frame.png", b"\x89PNG\r\n\x1a\n1234", "image/png")})
        assert r.status_code == 200
        uploaded_path = r.json()["path"]

        r = client.get("/api/media/file", params={"path": uploaded_path})
        assert r.status_code == 200
        assert r.content.startswith(b"\x89PNG")

        # Path traversal blocked
        outside = tmp_path / "outside.txt"
        outside.write_text("nope", encoding="utf-8")
        r = client.get("/api/media/file", params={"path": str(outside)})
        assert r.status_code == 403

        # Training configs
        r = client.get("/api/training/configs")
        assert r.status_code == 200
        assert r.json()["configs"][0]["name"] == "lora_t2v.yaml"

        r = client.put("/api/training/configs/my_lora.yaml", json={"yaml_text": "steps: 250\n"})
        assert r.status_code == 200
        assert r.json()["parsed"]["steps"] == 250


def test_job_enqueue_and_lifecycle(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    data = tmp_path / "data"
    repo.mkdir()
    app = create_app(
        repo_root=repo,
        data_dir=data,
        executable=[sys.executable, "-c", "import sys; print('Stage 1: Step 1/1'); sys.exit(0)"],
    )
    with TestClient(app) as client:
        r = client.post(
            "/api/jobs",
            json={"params": {"kind": "train", "config": "lora_t2v.yaml"}},
        )
        assert r.status_code == 201
        job_id = r.json()["job"]["id"]

        # Wait briefly for dummy subprocess to finish
        status = None
        for _ in range(40):
            jr = client.get(f"/api/jobs/{job_id}")
            assert jr.status_code == 200
            status = jr.json()["job"]["status"]
            if status in ("completed", "failed"):
                break
            time.sleep(0.05)
        assert status == "completed"

        dr = client.delete(f"/api/jobs/{job_id}")
        assert dr.status_code == 200
        assert dr.json()["deleted"] is True
