"""Live forecast storage, 30s resolution, spike labeling, pinball loss, and SQLite persistence."""

from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiosqlite
import numpy as np

from regimeradar.engine.pipeline import compute_future_rv30
from regimeradar.features.volatility import VOL_EPS
from regimeradar.models.baselines import pinball_loss


@dataclass
class PendingForecast:
    forecast_sec: int
    rv30_now: float
    preds: dict[str, dict[str, float]]
    features: dict[str, float] = field(default_factory=dict)


class ForecastLabeler:
    """Persists 1Hz forecasts, resolves them at t+30s, and tracks rolling scoreboard stats."""

    def __init__(self, db_path: str | Path = "data/regimeradar.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: aiosqlite.Connection | None = None
        self._pending: deque[PendingForecast] = deque()
        self._mid_history: deque[tuple[int, float]] = deque(maxlen=600)
        self._rv_now_history: deque[tuple[int, float]] = deque(maxlen=3600)
        self._resolved_history: deque[dict[str, Any]] = deque(maxlen=3600)

    async def init_db(self) -> None:
        """Open SQLite connection and ensure schema exists."""
        self._conn = await aiosqlite.connect(self.db_path)
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS forecasts (
                forecast_sec INTEGER PRIMARY KEY,
                rv30_now REAL NOT NULL,
                preds_json TEXT NOT NULL,
                resolved INTEGER NOT NULL DEFAULT 0,
                resolved_sec INTEGER,
                actual_rv30 REAL,
                actual_log_rv30 REAL,
                spike_threshold REAL,
                is_spike INTEGER,
                losses_json TEXT
            );
            """
        )
        await self._conn.commit()
        await self._hydrate_recent()

    async def _hydrate_recent(self, window_seconds: int = 3600) -> None:
        """Load the trailing 1h of resolved forecasts from SQLite so restarts preserve scoreboard."""
        if self._conn is None:
            return
        cutoff = int(time.time()) - window_seconds
        cur = await self._conn.execute(
            """
            SELECT forecast_sec, resolved_sec, actual_rv30, actual_log_rv30,
                   spike_threshold, is_spike, preds_json, losses_json
            FROM forecasts
            WHERE resolved = 1 AND resolved_sec >= ?
            ORDER BY resolved_sec ASC;
            """,
            (cutoff,),
        )
        rows = await cur.fetchall()
        for r in rows:
            self._resolved_history.append(
                {
                    "forecast_sec": int(r[0]),
                    "resolved_sec": int(r[1]),
                    "actual_rv30": float(r[2]),
                    "actual_log_rv30": float(r[3]),
                    "spike_threshold": float(r[4] or 0.0),
                    "is_spike": bool(r[5]),
                    "preds": json.loads(r[6]),
                    "losses": json.loads(r[7]),
                    "features": {},
                }
            )

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    def current_spike_threshold(self, now_sec: int) -> float:
        """Trailing 1-hour 80th percentile of RV30 (falls back to current RV30 during warmup)."""
        cutoff = now_sec - 3600
        resolved_vals = [r["actual_rv30"] for r in self._resolved_history if r["resolved_sec"] >= cutoff]
        if len(resolved_vals) >= 15:
            return float(np.quantile(resolved_vals, 0.80))
        warmup_vals = [v for t, v in self._rv_now_history if t >= cutoff and v > 0.0]
        if len(warmup_vals) >= 10:
            return float(np.quantile(warmup_vals, 0.80))
        return 0.0

    async def record_and_resolve(
        self,
        sec: int,
        mid: float,
        rv30_now: float,
        preds: dict[str, dict[str, float]],
        features: dict[str, float] | None = None,
    ) -> list[dict[str, Any]]:
        """Store new forecast at `sec` and resolve any pending forecasts with forecast_sec + 30 <= sec."""
        self._mid_history.append((sec, mid))
        self._rv_now_history.append((sec, rv30_now))

        item = PendingForecast(
            forecast_sec=sec,
            rv30_now=rv30_now,
            preds=preds,
            features=dict(features) if features else {},
        )
        self._pending.append(item)

        if self._conn is not None:
            await self._conn.execute(
                """
                INSERT OR REPLACE INTO forecasts (forecast_sec, rv30_now, preds_json, resolved)
                VALUES (?, ?, ?, 0);
                """,
                (sec, rv30_now, json.dumps(preds)),
            )

        resolved_events: list[dict[str, Any]] = []
        while self._pending and self._pending[0].forecast_sec + 30 <= sec:
            pf = self._pending.popleft()
            actual_rv30 = compute_future_rv30(self._mid_history, pf.forecast_sec)
            if actual_rv30 is None:
                continue
            actual_log_rv30 = math.log(actual_rv30 + VOL_EPS)
            threshold = self.current_spike_threshold(sec)
            is_spike = bool(threshold > 0.0 and actual_rv30 > threshold)

            losses: dict[str, dict[str, float]] = {}
            for model_name, q in pf.preds.items():
                l10 = pinball_loss(actual_log_rv30, q["q10"], 0.10)
                l50 = pinball_loss(actual_log_rv30, q["q50"], 0.50)
                l90 = pinball_loss(actual_log_rv30, q["q90"], 0.90)
                covered = 1.0 if q["q10"] <= actual_log_rv30 <= q["q90"] else 0.0
                losses[model_name] = {
                    "q10_loss": l10,
                    "q50_loss": l50,
                    "q90_loss": l90,
                    "mean_pinball": (l10 + l50 + l90) / 3.0,
                    "mae_q50": abs(actual_log_rv30 - q["q50"]),
                    "covered_80": covered,
                }

            resolved_record = {
                "forecast_sec": pf.forecast_sec,
                "resolved_sec": sec,
                "actual_rv30": actual_rv30,
                "actual_log_rv30": actual_log_rv30,
                "spike_threshold": threshold,
                "is_spike": is_spike,
                "preds": pf.preds,
                "losses": losses,
                "features": pf.features,
            }
            self._resolved_history.append(resolved_record)
            resolved_events.append(resolved_record)

            if self._conn is not None:
                await self._conn.execute(
                    """
                    UPDATE forecasts
                    SET resolved = 1,
                        resolved_sec = ?,
                        actual_rv30 = ?,
                        actual_log_rv30 = ?,
                        spike_threshold = ?,
                        is_spike = ?,
                        losses_json = ?
                    WHERE forecast_sec = ?;
                    """,
                    (
                        sec,
                        actual_rv30,
                        actual_log_rv30,
                        threshold,
                        int(is_spike),
                        json.dumps(losses),
                        pf.forecast_sec,
                    ),
                )

        if self._conn is not None:
            await self._conn.commit()
        return resolved_events

    def get_scoreboard(self, now_sec: int | None = None, window_seconds: int = 3600) -> dict[str, Any]:
        """Compute rolling scoreboard metrics (mean pinball loss, lift vs EWMA, 80% coverage)."""
        if not self._resolved_history:
            return {"window_seconds": window_seconds, "n_resolved": 0, "models": {}, "reliability": []}

        ref_sec = now_sec if now_sec is not None else self._resolved_history[-1]["resolved_sec"]
        cutoff = ref_sec - window_seconds
        recent = [r for r in self._resolved_history if r["resolved_sec"] >= cutoff]
        if not recent:
            return {"window_seconds": window_seconds, "n_resolved": 0, "models": {}, "reliability": []}

        model_stats: dict[str, dict[str, list[float]]] = {}
        reliability_pairs: dict[str, dict[str, list[float]]] = {}
        for r in recent:
            y = r["actual_log_rv30"]
            for name, mloss in r["losses"].items():
                bucket = model_stats.setdefault(
                    name,
                    {"pinball": [], "mae": [], "cov": [], "q10_hit": [], "q50_hit": [], "q90_hit": []},
                )
                bucket["pinball"].append(mloss["mean_pinball"])
                bucket["mae"].append(mloss["mae_q50"])
                bucket["cov"].append(mloss["covered_80"])
                q = r["preds"][name]
                bucket["q10_hit"].append(1.0 if y <= q["q10"] else 0.0)
                bucket["q50_hit"].append(1.0 if y <= q["q50"] else 0.0)
                bucket["q90_hit"].append(1.0 if y <= q["q90"] else 0.0)
                reliability_pairs[name] = bucket

        ewma_mean = (
            float(np.mean(model_stats["ewma"]["pinball"]))
            if "ewma" in model_stats and model_stats["ewma"]["pinball"]
            else None
        )

        summary: dict[str, Any] = {}
        reliability: list[dict[str, Any]] = []
        for name, b in model_stats.items():
            mean_pb = float(np.mean(b["pinball"]))
            lift = ((ewma_mean - mean_pb) / ewma_mean) if (ewma_mean and ewma_mean > 0.0) else 0.0
            summary[name] = {
                "n": len(b["pinball"]),
                "mean_pinball": mean_pb,
                "mae_q50": float(np.mean(b["mae"])),
                "coverage_80": float(np.mean(b["cov"])),
                "lift_vs_ewma": lift,
            }
            reliability.append(
                {
                    "model": name,
                    "empirical_q10": float(np.mean(b["q10_hit"])),
                    "empirical_q50": float(np.mean(b["q50_hit"])),
                    "empirical_q90": float(np.mean(b["q90_hit"])),
                }
            )

        return {
            "window_seconds": window_seconds,
            "n_resolved": len(recent),
            "models": summary,
            "reliability": reliability,
        }
