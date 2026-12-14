"""Tests for FastAPI endpoints, proxy IP extraction, DB hydration, and CORS."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from regimeradar.api.main import create_app, extract_client_ip
from regimeradar.engine.labeler import ForecastLabeler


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


def test_extract_client_ip_prefers_cloudflare_and_xff() -> None:
    assert extract_client_ip({"cf-connecting-ip": "203.0.113.5"}, "127.0.0.1") == "203.0.113.5"
    assert (
        extract_client_ip({"x-forwarded-for": "198.51.100.9, 10.0.0.1"}, "127.0.0.1")
        == "198.51.100.9"
    )
    assert extract_client_ip({}, "127.0.0.2") == "127.0.0.2"


def test_labeler_hydrates_scoreboard_from_sqlite(tmp_path: Path) -> None:
    db = tmp_path / "hydrate.db"

    async def seed() -> None:
        lbl = ForecastLabeler(db_path=db)
        await lbl.init_db()
        now = int(time.time())
        assert lbl._conn is not None
        await lbl._conn.execute(
            """
            INSERT INTO forecasts
            (forecast_sec, rv30_now, preds_json, resolved, resolved_sec, actual_rv30, actual_log_rv30, spike_threshold, is_spike, losses_json)
            VALUES (?, ?, ?, 1, ?, ?, ?, ?, 0, ?);
            """,
            (
                now - 60,
                0.0002,
                json.dumps({"ewma": {"q10": -9.0, "q50": -8.5, "q90": -8.0}}),
                now - 30,
                0.0002,
                -8.5,
                0.0003,
                json.dumps({"ewma": {"mean_pinball": 0.05, "mae_q50": 0.0, "covered_80": 1.0}}),
            ),
        )
        await lbl._conn.commit()
        await lbl.close()

    asyncio.run(seed())

    app = create_app(db_path=db, artifacts_dir=tmp_path / "no_artifacts", disable_live=True)
    with TestClient(app) as client:
        r = client.get("/api/scoreboard")
        assert r.status_code == 200
        assert r.json()["n_resolved"] == 1
        assert "ewma" in r.json()["models"]


def test_cors_header_when_configured(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("REGIMERADAR_CORS_ORIGINS", "https://regimeradar.pages.dev")
    app = create_app(
        db_path=tmp_path / "cors.db",
        artifacts_dir=tmp_path / "no_artifacts",
        disable_live=True,
    )
    with TestClient(app) as client:
        r = client.get("/api/health", headers={"Origin": "https://regimeradar.pages.dev"})
        assert r.status_code == 200
        assert r.headers.get("access-control-allow-origin") == "https://regimeradar.pages.dev"
