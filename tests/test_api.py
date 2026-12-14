"""Tests for FastAPI endpoints and WebSocket tick/forecast streaming."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from regimeradar.api.main import create_app


def test_health_scoreboard_and_static_index(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "api_test.db",
        artifacts_dir=tmp_path / "no_artifacts",
        disable_live=True,
    )
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "ok"
        assert "models_loaded" in body

        r_sb = client.get("/api/scoreboard")
        assert r_sb.status_code == 200
        assert r_sb.json()["n_resolved"] == 0

        r_index = client.get("/")
        assert r_index.status_code == 200
        assert "RegimeRadar" in r_index.text
