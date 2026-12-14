"""FastAPI application serving the RegimeRadar dashboard, REST APIs, and /ws stream."""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import orjson
from fastapi import Cookie, FastAPI, HTTPException, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from regimeradar.api.state import RadarEngine
from regimeradar.ingest.binance_ws import stream_events

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
WEB_DIR = Path(os.getenv("REGIMERADAR_WEB_DIR", str(PROJECT_ROOT / "web")))


class GamePredictRequest(BaseModel):
    round_id: int
    nickname: str = Field(default="anon", max_length=24)
    choice: str
    confidence: float = Field(default=0.70, ge=0.50, le=0.99)


def create_app(
    db_path: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
    disable_live: bool | None = None,
) -> FastAPI:
    """Create and configure the RegimeRadar FastAPI application."""
    resolved_db = Path(db_path) if db_path else PROJECT_ROOT / "data" / "regimeradar.db"
    resolved_artifacts = Path(artifacts_dir) if artifacts_dir else PROJECT_ROOT / "artifacts"
    live_disabled = (
        disable_live
        if disable_live is not None
        else os.getenv("REGIMERADAR_DISABLE_LIVE", "0") == "1"
    )

    engine = RadarEngine(db_path=resolved_db, artifacts_dir=resolved_artifacts)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await engine.labeler.init_db()
        if engine.game_manager is not None:
            await engine.game_manager.init_db()

        stop_event = asyncio.Event()
        tasks: list[asyncio.Task[Any]] = []

        async def ingest_loop() -> None:
            try:
                async for event in stream_events(stop_event=stop_event):
                    forecast_msgs, resolved_msgs = await engine.process_event(event)
                    for msg in forecast_msgs:
                        await engine.ws_manager.broadcast_json(msg)
                    for msg in resolved_msgs:
                        await engine.ws_manager.broadcast_json(msg)
                    if stop_event.is_set():
                        break
            except asyncio.CancelledError:
                pass
            except Exception:
                engine.ws_connected = False
                logger.exception("Ingest loop error")

        async def tick_loop() -> None:
            try:
                while not stop_event.is_set():
                    tick = engine.build_tick_message()
                    if tick is not None:
                        await engine.ws_manager.broadcast_json(tick)
                    await asyncio.sleep(0.25)
            except asyncio.CancelledError:
                pass

        if not live_disabled:
            tasks.append(asyncio.create_task(ingest_loop(), name="ingest_loop"))
            tasks.append(asyncio.create_task(tick_loop(), name="tick_loop"))

        app.state.engine = engine
        try:
            yield
        finally:
            stop_event.set()
            for t in tasks:
                t.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            await engine.labeler.close()
            if engine.game_manager is not None:
                await engine.game_manager.close()

    app = FastAPI(title="RegimeRadar", version="0.1.0", lifespan=lifespan)
    app.state.engine = engine

    @app.get("/api/health")
    async def health() -> JSONResponse:
        sb = engine.labeler.get_scoreboard()
        hmm_hours = getattr(engine.hmm_model, "trained_hours", 0.0) if engine.hmm_model else 0.0
        lgbm_hours = getattr(engine.lgbm_model, "trained_hours", 0.0) if engine.lgbm_model else 0.0
        return JSONResponse(
            {
                "status": "ok",
                "ws_connected": engine.ws_connected,
                "clients": engine.ws_manager.count,
                "last_tick_ts": engine.last_tick_ts,
                "n_resolved": sb["n_resolved"],
                "models_loaded": {
                    "hmm": engine.hmm_model is not None,
                    "lgbm": engine.lgbm_model is not None,
                    "river": engine.river_model is not None,
                },
                "trained_hours": max(hmm_hours, lgbm_hours),
            }
        )

    @app.get("/api/scoreboard")
    async def scoreboard(window_seconds: int = 3600) -> JSONResponse:
        sb = engine.labeler.get_scoreboard(window_seconds=window_seconds)
        sb["disclaimer"] = (
            "Educational & paper-trading research only. Live sample metrics reflect "
            "recent session data and are not investment advice."
        )
        return JSONResponse(sb)

    @app.get("/api/history")
    async def history() -> JSONResponse:
        return JSONResponse({"points": list(engine.history)})

    @app.post("/api/game/predict")
    async def game_predict(
        body: GamePredictRequest,
        response: Response,
        rr_session: str | None = Cookie(default=None),
    ) -> JSONResponse:
        if engine.game_manager is None:
            raise HTTPException(status_code=503, detail="Game manager unavailable")
        session_id = rr_session or uuid.uuid4().hex
        now_sec = int(engine.last_tick_ts) if engine.last_tick_ts > 0 else int(time.time())
        ok, msg = engine.game_manager.submit_prediction(
            round_id=body.round_id,
            session_id=session_id,
            nickname=body.nickname,
            choice=body.choice,
            confidence=body.confidence,
            now_sec=now_sec,
        )
        if not ok:
            status_code = 409 if "Duplicate" in msg else 400
            raise HTTPException(status_code=status_code, detail=msg)
        resp = JSONResponse({"status": "ok", "message": msg, "round_id": body.round_id})
        if rr_session is None:
            resp.set_cookie("rr_session", session_id, httponly=True, samesite="lax", max_age=86400 * 30)
        return resp

    @app.get("/api/game/leaderboard")
    async def game_leaderboard() -> JSONResponse:
        if engine.game_manager is None:
            return JSONResponse({"entries": []})
        entries = await engine.game_manager.get_daily_leaderboard()
        return JSONResponse({"entries": entries})

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        client_ip = ws.client.host if ws.client else "unknown"
        accepted = await engine.ws_manager.connect(ws, client_ip)
        if not accepted:
            return
        try:
            tick = engine.build_tick_message()
            if tick is not None:
                await ws.send_text(orjson.dumps(tick).decode("utf-8"))
            if engine.latest_forecast is not None:
                await ws.send_text(orjson.dumps(engine.latest_forecast).decode("utf-8"))
            while True:
                # Keep socket alive; ignore client pings or echo
                await ws.receive_text()
        except WebSocketDisconnect:
            engine.ws_manager.disconnect(ws)
        except Exception:
            engine.ws_manager.disconnect(ws)

    if WEB_DIR.exists():
        app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")

    return app


app = create_app()
