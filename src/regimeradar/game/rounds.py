"""Server-authoritative 35s round loop (5s open lock-in + 30s resolve) and SQLite leaderboard."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiosqlite

from regimeradar.features.volatility import VOL_EPS


def estimate_spike_probability(
    model_preds: dict[str, dict[str, float]],
    spike_threshold: float,
) -> float:
    """Convert model quantile bands into an implied P(RV30 > spike_threshold)."""
    if spike_threshold <= 0.0:
        return 0.20
    q = model_preds.get("lgbm") or model_preds.get("river") or model_preds.get("ewma")
    if not q:
        return 0.20
    thresh_log = math.log(spike_threshold + VOL_EPS)
    spread = max((q["q90"] - q["q10"]) / 2.56, 0.05)
    z = (q["q50"] - thresh_log) / spread
    return 1.0 / (1.0 + math.exp(-max(min(z, 10.0), -10.0)))


@dataclass
class ActiveRound:
    round_id: int
    start_sec: int
    lock_sec: int
    resolve_sec: int
    phase: str = "open"
    model_prob_spike: float = 0.20
    submissions: dict[str, dict[str, Any]] = field(default_factory=dict)


class GameRoundManager:
    """Manages Beat the Regime rounds, duplicate/late rejection, Brier scoring, and leaderboard."""

    LOCK_WINDOW_SEC = 5
    RESOLVE_WINDOW_SEC = 30

    def __init__(self, db_path: str | Path = "data/regimeradar.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: aiosqlite.Connection | None = None
        self.current_round: ActiveRound | None = None
        self._next_round_id = 1
        self.last_result_text: str | None = None
        self.last_resolved_round_id: int = 0

    async def init_db(self) -> None:
        self._conn = await aiosqlite.connect(self.db_path)
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS game_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                round_id INTEGER NOT NULL,
                utc_date TEXT NOT NULL,
                session_id TEXT NOT NULL,
                nickname TEXT NOT NULL,
                choice TEXT NOT NULL,
                p_spike REAL NOT NULL,
                outcome INTEGER,
                score REAL,
                created_ts INTEGER NOT NULL,
                UNIQUE(round_id, session_id)
            );
            """
        )
        cur = await self._conn.execute("SELECT COALESCE(MAX(round_id), 0) FROM game_predictions;")
        row = await cur.fetchone()
        if row and row[0]:
            self._next_round_id = int(row[0]) + 1
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    def _start_round(self, sec: int, model_prob_spike: float) -> ActiveRound:
        rid = self._next_round_id
        self._next_round_id += 1
        return ActiveRound(
            round_id=rid,
            start_sec=sec,
            lock_sec=sec + self.LOCK_WINDOW_SEC,
            resolve_sec=sec + self.LOCK_WINDOW_SEC + self.RESOLVE_WINDOW_SEC,
            phase="open",
            model_prob_spike=model_prob_spike,
        )

    def submit_prediction(
        self,
        round_id: int,
        session_id: str,
        nickname: str,
        choice: str,
        confidence: float,
        now_sec: int,
    ) -> tuple[bool, str]:
        """Validate and record a player's Spike/Calm pick for the open round."""
        rnd = self.current_round
        if rnd is None or round_id != rnd.round_id:
            return False, "Round has expired or does not exist"
        if rnd.phase != "open" or now_sec >= rnd.lock_sec:
            return False, "Round is already locked"
        if session_id in rnd.submissions:
            return False, "Duplicate prediction for this round"

        clean_choice = choice.lower().strip()
        if clean_choice not in ("spike", "calm"):
            return False, "Choice must be 'spike' or 'calm'"
        conf = max(0.50, min(0.99, float(confidence)))
        p_spike = conf if clean_choice == "spike" else (1.0 - conf)
        clean_nick = (nickname or "anon").strip()[:24] or "anon"

        rnd.submissions[session_id] = {
            "session_id": session_id,
            "nickname": clean_nick,
            "choice": clean_choice,
            "p_spike": p_spike,
            "created_ts": now_sec,
        }
        return True, "Prediction locked"

    async def on_second(
        self,
        sec: int,
        actual_rv30_ready: dict[str, Any] | None,
        model_preds: dict[str, dict[str, float]],
        spike_threshold: float,
    ) -> dict[str, Any]:
        """Advance round state machine at 1Hz and score finished rounds."""
        prob = estimate_spike_probability(model_preds, spike_threshold)
        if self.current_round is None:
            self.current_round = self._start_round(sec, prob)

        rnd = self.current_round
        if rnd.phase == "open":
            rnd.model_prob_spike = prob
            if sec >= rnd.lock_sec:
                rnd.phase = "locked"

        if rnd.phase == "locked" and sec >= rnd.resolve_sec:
            is_spike = bool(actual_rv30_ready["is_spike"]) if actual_rv30_ready else False
            outcome = 1 if is_spike else 0
            utc_date = dt.datetime.fromtimestamp(sec, tz=dt.UTC).strftime("%Y-%m-%d")

            n_players = len(rnd.submissions)
            if self._conn is not None and rnd.submissions:
                for sub in rnd.submissions.values():
                    brier = (sub["p_spike"] - outcome) ** 2
                    score = 100.0 * (1.0 - brier)
                    await self._conn.execute(
                        """
                        INSERT OR IGNORE INTO game_predictions
                        (round_id, utc_date, session_id, nickname, choice, p_spike, outcome, score, created_ts)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            rnd.round_id,
                            utc_date,
                            sub["session_id"],
                            sub["nickname"],
                            sub["choice"],
                            sub["p_spike"],
                            outcome,
                            score,
                            sub["created_ts"],
                        ),
                    )
                await self._conn.commit()

            outcome_label = "SPIKE" if is_spike else "CALM"
            self.last_resolved_round_id = rnd.round_id
            self.last_result_text = (
                f"Round #{rnd.round_id} resolved: {outcome_label} "
                f"(model had {(rnd.model_prob_spike * 100):.0f}% spike prob, {n_players} player(s))."
            )
            self.current_round = self._start_round(sec, prob)
            rnd = self.current_round

        seconds_left = (
            max(0.0, float(rnd.lock_sec - sec))
            if rnd.phase == "open"
            else max(0.0, float(rnd.resolve_sec - sec))
        )
        return {
            "round_id": rnd.round_id,
            "phase": rnd.phase,
            "seconds_left": seconds_left,
            # Hide model prediction until lock-in
            "model_prob_spike": None if rnd.phase == "open" else round(rnd.model_prob_spike, 4),
            "last_result_text": self.last_result_text,
        }

    async def get_daily_leaderboard(
        self,
        limit: int = 10,
        utc_date: str | None = None,
    ) -> list[dict[str, Any]]:
        if self._conn is None:
            return []
        today = utc_date or dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")
        cur = await self._conn.execute(
            """
            SELECT nickname, AVG(score) AS avg_score, COUNT(*) AS rounds
            FROM game_predictions
            WHERE utc_date = ? AND score IS NOT NULL
            GROUP BY session_id, nickname
            ORDER BY avg_score DESC, rounds DESC
            LIMIT ?;
            """,
            (today, limit),
        )
        rows = await cur.fetchall()
        return [
            {"nickname": r[0], "avg_score": float(r[1]), "rounds": int(r[2])}
            for r in rows
        ]
