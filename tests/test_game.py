"""Tests for Beat the Regime game rounds, Brier scoring, and per-IP WS cap."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from fastapi.testclient import TestClient

from regimeradar.api.main import create_app
from regimeradar.api.state import ConnectionManager
from regimeradar.game.rounds import GameRoundManager


def test_game_round_lifecycle_duplicate_and_late_rejection(tmp_path: Path) -> None:
    async def run() -> None:
        gm = GameRoundManager(db_path=tmp_path / "game.db")
        await gm.init_db()
        preds = {"ewma": {"q10": -9.0, "q50": -8.5, "q90": -8.0}}
        t0 = int(time.time())

        # Start round at t0 (open until t0+5, resolves at t0+35)
        st = await gm.on_second(t0, None, preds, spike_threshold=0.0003)
        assert st["phase"] == "open"
        assert st["model_prob_spike"] is None  # hidden during open phase
        rid = st["round_id"]

        ok, msg = gm.submit_prediction(rid, "sess1", "alice", "spike", 0.80, now_sec=t0 + 1)
        assert ok, msg

        # Duplicate rejected
        ok_dup, msg_dup = gm.submit_prediction(rid, "sess1", "alice", "calm", 0.70, now_sec=t0 + 2)
        assert not ok_dup
        assert "Duplicate" in msg_dup

        # Advance to lock-in at t0+5
        st_lock = await gm.on_second(t0 + 5, None, preds, spike_threshold=0.0003)
        assert st_lock["phase"] == "locked"
        assert st_lock["model_prob_spike"] is not None  # revealed after lock-in

        # Late submission rejected
        ok_late, _ = gm.submit_prediction(rid, "sess2", "bob", "calm", 0.75, now_sec=t0 + 6)
        assert not ok_late

        # Resolve at t0+35 with is_spike=True -> alice picked spike p=0.8 -> Brier=(0.8-1)^2=0.04 -> score=96.0
        st_res = await gm.on_second(t0 + 35, {"is_spike": True}, preds, spike_threshold=0.0003)
        assert st_res["round_id"] == rid + 1
        assert "SPIKE" in (st_res["last_result_text"] or "")

        board = await gm.get_daily_leaderboard()
        assert len(board) == 1
        assert board[0]["nickname"] == "alice"
        assert abs(board[0]["avg_score"] - 96.0) < 1e-6
        await gm.close()

    asyncio.run(run())


def test_game_api_endpoints(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "api_game.db",
        artifacts_dir=tmp_path / "no_artifacts",
        disable_live=True,
    )
    with TestClient(app) as client:
        r_lb = client.get("/api/game/leaderboard")
        assert r_lb.status_code == 200
        assert r_lb.json() == {"entries": []}

        # No active round when disable_live=True -> 400
        r_pred = client.post(
            "/api/game/predict",
            json={"round_id": 1, "nickname": "tester", "choice": "calm", "confidence": 0.7},
        )
        assert r_pred.status_code == 400


def test_ws_per_ip_connection_cap() -> None:
    mgr = ConnectionManager(max_per_ip=2)
    assert mgr.can_connect("1.2.3.4")
    mgr._ip_counts["1.2.3.4"] = 2
    assert not mgr.can_connect("1.2.3.4")
    assert mgr.can_connect("5.6.7.8")
