"""Runtime engine state coordinating pipeline, models, labeler, and WS broadcast."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from pathlib import Path
from typing import Any

import orjson
from fastapi import WebSocket

from regimeradar.engine.labeler import ForecastLabeler
from regimeradar.engine.pipeline import FeaturePipeline
from regimeradar.game.rounds import GameRoundManager
from regimeradar.models.baselines import EwmaForecaster, PersistenceForecaster, rv_to_log

logger = logging.getLogger(__name__)


def rule_based_regime(features: dict[str, float], spike_threshold: float) -> dict[str, Any]:
    """Fallback causal regime indicator before an HMM artifact is trained."""
    rv30 = features.get("rv_30s", 0.0)
    spread = features.get("spread_bps", 0.0)
    intensity = features.get("trade_intensity_ratio", 1.0)

    if spike_threshold > 0.0 and rv30 > spike_threshold * 1.25:
        probs = {"Calm": 0.05, "Active": 0.25, "Flash": 0.70}
        state = "Flash"
    elif (spike_threshold > 0.0 and rv30 > spike_threshold * 0.7) or intensity > 2.2 or spread > 1.5:
        probs = {"Calm": 0.20, "Active": 0.65, "Flash": 0.15}
        state = "Active"
    else:
        probs = {"Calm": 0.78, "Active": 0.19, "Flash": 0.03}
        state = "Calm"

    return {
        "state": state,
        "probs": probs,
        "source": "rule-based (placeholder until HMM trained)",
        "trained_hours": 0.0,
    }


class ConnectionManager:
    """Manages WebSocket clients with a per-IP connection limit."""

    def __init__(self, max_per_ip: int = 5) -> None:
        self.max_per_ip = max_per_ip
        self._clients: dict[WebSocket, str] = {}
        self._ip_counts: dict[str, int] = {}

    def can_connect(self, client_ip: str) -> bool:
        return self._ip_counts.get(client_ip, 0) < self.max_per_ip

    async def connect(self, ws: WebSocket, client_ip: str) -> bool:
        if not self.can_connect(client_ip):
            await ws.close(code=1008, reason="Too many connections from this IP")
            return False
        await ws.accept()
        self._clients[ws] = client_ip
        self._ip_counts[client_ip] = self._ip_counts.get(client_ip, 0) + 1
        return True

    def disconnect(self, ws: WebSocket) -> None:
        ip = self._clients.pop(ws, None)
        if ip is not None:
            remaining = self._ip_counts.get(ip, 1) - 1
            if remaining <= 0:
                self._ip_counts.pop(ip, None)
            else:
                self._ip_counts[ip] = remaining

    @property
    def count(self) -> int:
        return len(self._clients)

    async def broadcast_json(self, payload: dict[str, Any]) -> None:
        if not self._clients:
            return
        text = orjson.dumps(payload).decode("utf-8")
        dead: list[WebSocket] = []
        for ws in list(self._clients.keys()):
            try:
                await asyncio.wait_for(ws.send_text(text), timeout=1.0)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


class RadarEngine:
    """Holds live ingest state, models, 30s labeler, and recent chart history."""

    def __init__(
        self,
        db_path: str | Path = "data/regimeradar.db",
        artifacts_dir: str | Path = "artifacts",
    ) -> None:
        self.pipeline = FeaturePipeline()
        self.labeler = ForecastLabeler(db_path=db_path)
        self.artifacts_dir = Path(artifacts_dir)
        self.persistence = PersistenceForecaster()
        self.ewma = EwmaForecaster()
        self.hmm_model: Any | None = None
        self.lgbm_model: Any | None = None
        self.river_model: Any | None = None
        self.game_manager = GameRoundManager(db_path=db_path)
        self.ws_manager = ConnectionManager(max_per_ip=5)

        self.ws_connected: bool = False
        self.last_tick_ts: float = 0.0
        self.latest_bids: list[tuple[float, float]] = []
        self.latest_asks: list[tuple[float, float]] = []
        self.latest_book_features: dict[str, float] = self.pipeline.latest_book_features
        self.latest_forecast: dict[str, Any] | None = None
        self.history: deque[dict[str, Any]] = deque(maxlen=300)

        self._load_optional_models()

    def _load_optional_models(self) -> None:
        """Load trained HMM, LightGBM, and River/Conformal models if present."""
        try:
            from regimeradar.models.hmm_regime import OnlineHMMRegimeFilter

            hmm_path = self.artifacts_dir / "hmm_regime.joblib"
            if hmm_path.exists():
                self.hmm_model = OnlineHMMRegimeFilter.load(hmm_path)
                logger.info("Loaded HMM regime model from %s", hmm_path)
        except Exception as exc:
            logger.warning("HMM model not loaded: %s", exc)

        try:
            from regimeradar.models.lgbm_quantile import LGBMQuantileForecaster

            lgbm_path = self.artifacts_dir / "lgbm_quantile.joblib"
            if lgbm_path.exists():
                self.lgbm_model = LGBMQuantileForecaster.load(lgbm_path)
                logger.info("Loaded LightGBM quantile model from %s", lgbm_path)
        except Exception as exc:
            logger.warning("LightGBM model not loaded: %s", exc)

        try:
            from regimeradar.models.river_adaptive import RiverConformalForecaster

            self.river_model = RiverConformalForecaster()
        except Exception as exc:
            logger.warning("River adaptive model not initialized: %s", exc)

    def build_tick_message(self) -> dict[str, Any] | None:
        if not self.latest_bids or not self.latest_asks:
            return None
        bf = self.latest_book_features
        return {
            "type": "tick",
            "ts": self.last_tick_ts or time.time(),
            "mid": bf.get("mid", 0.0),
            "spread_bps": bf.get("spread_bps", 0.0),
            "imbalance_5": bf.get("imbalance_5", 0.0),
            "imbalance_10": bf.get("imbalance_10", 0.0),
            "imbalance_20": bf.get("imbalance_20", 0.0),
            "microprice_offset_bps": bf.get("microprice_offset_bps", 0.0),
            "bids": [[p, q] for p, q in self.latest_bids[:20]],
            "asks": [[p, q] for p, q in self.latest_asks[:20]],
        }

    async def process_event(self, event: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Feed one normalized Binance event and return (forecast_msgs, resolved_msgs)."""
        self.ws_connected = True
        self.last_tick_ts = float(event["recv_ts"])
        if event.get("type") == "book":
            self.latest_bids = list(event.get("bids", []))
            self.latest_asks = list(event.get("asks", []))

        rows = self.pipeline.on_event(event)
        self.latest_book_features = self.pipeline.latest_book_features

        forecast_msgs: list[dict[str, Any]] = []
        resolved_msgs: list[dict[str, Any]] = []

        for row in rows:
            sec = int(row["sec"])
            spike_thresh = self.labeler.current_spike_threshold(sec)

            if self.hmm_model is not None:
                regime_info = self.hmm_model.step(row)
            else:
                regime_info = rule_based_regime(row, spike_thresh)

            enriched_row = dict(row)
            probs = regime_info.get("probs", {})
            enriched_row["hmm_p_calm"] = float(probs.get("Calm", 0.34))
            enriched_row["hmm_p_active"] = float(probs.get("Active", 0.33))
            enriched_row["hmm_p_flash"] = float(probs.get("Flash", 0.33))

            preds: dict[str, dict[str, float]] = {
                "persistence": self.persistence.predict(enriched_row),
                "ewma": self.ewma.predict(enriched_row),
            }
            if self.lgbm_model is not None:
                preds["lgbm"] = self.lgbm_model.predict(enriched_row)
            if self.river_model is not None:
                preds["river"] = self.river_model.predict(enriched_row)

            resolved = await self.labeler.record_and_resolve(
                sec=sec,
                mid=row["mid"],
                rv30_now=row["rv_30s"],
                preds=preds,
                features=enriched_row,
            )

            for res in resolved:
                y_true = res["actual_log_rv30"]
                self.persistence.update(y_true, res["preds"]["persistence"]["q50"])
                self.ewma.update(y_true, res["preds"]["ewma"]["q50"])
                if self.river_model is not None and "river" in res["preds"]:
                    self.river_model.update(res["features"], y_true, res["preds"]["river"]["q50"])

                scoreboard = self.labeler.get_scoreboard(now_sec=sec)
                resolved_msgs.append(
                    {
                        "type": "resolved",
                        "forecast_ts": float(res["forecast_sec"]),
                        "resolved_ts": float(res["resolved_sec"]),
                        "actual_rv30": res["actual_rv30"],
                        "actual_log_rv30": y_true,
                        "is_spike": res["is_spike"],
                        "scoreboard": scoreboard,
                    }
                )

            game_state = None
            if self.game_manager is not None:
                game_state = await self.game_manager.on_second(
                    sec=sec,
                    actual_rv30_ready=(resolved[-1] if resolved else None),
                    model_preds=preds,
                    spike_threshold=spike_thresh,
                )

            forecast_msg = {
                "type": "forecast",
                "ts": float(sec),
                "mid": row["mid"],
                "rv_10s": row["rv_10s"],
                "rv_30s": row["rv_30s"],
                "rv_60s": row["rv_60s"],
                "log_rv_30s": rv_to_log(row["rv_30s"]),
                "ewma_vol": row["ewma_vol"],
                "spike_threshold": spike_thresh,
                "trade_count_5s": row["trade_count_5s"],
                "trade_intensity_ratio": row["trade_intensity_ratio"],
                "regime": regime_info,
                "models": preds,
                "game": game_state,
            }
            self.latest_forecast = forecast_msg
            self.history.append(
                {
                    "ts": float(sec),
                    "log_rv_30s": forecast_msg["log_rv_30s"],
                    "rv_30s": row["rv_30s"],
                    "models": preds,
                }
            )
            forecast_msgs.append(forecast_msg)

        return forecast_msgs, resolved_msgs
