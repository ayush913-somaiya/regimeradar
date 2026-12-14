"""Causal 1Hz feature pipeline for live streams and recorded Parquet replay."""

from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from regimeradar.features.book import compute_book_features
from regimeradar.features.trades import TradeWindowTracker
from regimeradar.features.volatility import VolatilityTracker


def compute_future_rv30(mids: Iterable[tuple[int, float]], forecast_sec: int) -> float | None:
    """Compute actual 30s realized vol strictly from 1s mids in [forecast_sec, forecast_sec+30]."""
    window = sorted((sec, mid) for sec, mid in mids if forecast_sec <= sec <= forecast_sec + 30 and mid > 0.0)
    if len(window) < 10:
        return None
    sq_returns: list[float] = []
    for i in range(1, len(window)):
        prev_mid = window[i - 1][1]
        curr_mid = window[i][1]
        if prev_mid > 0.0 and curr_mid > 0.0:
            r = math.log(curr_mid / prev_mid)
            sq_returns.append(r * r)
    if len(sq_returns) < 5:
        return None
    return math.sqrt((sum(sq_returns) / len(sq_returns)) * 30.0)


class FeaturePipeline:
    """Consumes normalized book/trade events and emits causal 1Hz feature rows."""

    def __init__(self, ewma_lambda: float = 0.94) -> None:
        self._trades = TradeWindowTracker(max_window_sec=300.0)
        self._vol = VolatilityTracker(ewma_lambda=ewma_lambda, max_history=300)
        self._latest_bids: list[tuple[float, float]] = []
        self._latest_asks: list[tuple[float, float]] = []
        self._prev_depth_25bps: float | None = None
        self._last_sec: int | None = None
        self.latest_book_features: dict[str, float] = compute_book_features([], [])

    def on_event(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        """Process one event and emit 0 or more 1Hz feature dicts strictly causally."""
        recv_ts = float(event["recv_ts"])
        curr_sec = int(recv_ts)

        # Emit completed second boundaries BEFORE incorporating any event belonging to curr_sec
        #? Actually, at boundary sec = last_sec + 1 .. curr_sec, events with recv_ts <= sec are causal.
        # Since events arrive monotonically, flushing seconds < curr_sec uses only events < curr_sec.
        emitted: list[dict[str, Any]] = []
        if self._last_sec is not None and curr_sec > self._last_sec and self._latest_bids and self._latest_asks:
            gap = curr_sec - self._last_sec
            start_sec = self._last_sec + 1 if gap <= 15 else curr_sec
            for sec in range(start_sec, curr_sec):
                emitted.append(self._emit_second(sec))
            self._last_sec = curr_sec - 1

        etype = event.get("type")
        if etype == "book":
            self._latest_bids = list(event.get("bids", []))
            self._latest_asks = list(event.get("asks", []))
            self.latest_book_features = compute_book_features(
                self._latest_bids,
                self._latest_asks,
                prev_depth_25bps=self._prev_depth_25bps,
            )
            if self._last_sec is None:
                self._last_sec = curr_sec - 1
        elif etype == "trade":
            self._trades.add_trade(
                recv_ts=recv_ts,
                price=float(event["price"]),
                qty=float(event["qty"]),
                is_buyer_maker=bool(event["is_buyer_maker"]),
            )

        if self._last_sec is not None and curr_sec > self._last_sec and self._latest_bids and self._latest_asks:
            emitted.append(self._emit_second(curr_sec))
            self._last_sec = curr_sec

        return emitted

    def _emit_second(self, sec: int) -> dict[str, Any]:
        book_feats = compute_book_features(
            self._latest_bids,
            self._latest_asks,
            prev_depth_25bps=self._prev_depth_25bps,
        )
        self._prev_depth_25bps = book_feats["depth_total_25bps"]
        trade_feats = self._trades.compute(float(sec))
        vol_feats = self._vol.step(sec, book_feats["mid"])
        row: dict[str, Any] = {"ts": float(sec), "sec": sec}
        row.update(book_feats)
        row.update(trade_feats)
        row.update(vol_feats)
        return row


def load_parquet_events(data_dir: str | Path) -> list[dict[str, Any]]:
    """Load recorded book and trade Parquet files sorted chronologically by recv_ts."""
    root = Path(data_dir)
    book_files = sorted(root.rglob("*_books.parquet"))
    trade_files = sorted(root.rglob("*_trades.parquet"))

    events: list[dict[str, Any]] = []
    for path in book_files:
        df = pd.read_parquet(path)
        for rec in df.to_dict(orient="records"):
            bids: list[tuple[float, float]] = []
            asks: list[tuple[float, float]] = []
            for i in range(20):
                bp = rec.get(f"bid_p{i}")
                bq = rec.get(f"bid_q{i}", 0.0)
                if bp is not None and not math.isnan(bp) and bq > 0.0:
                    bids.append((float(bp), float(bq)))
                ap = rec.get(f"ask_p{i}")
                aq = rec.get(f"ask_q{i}", 0.0)
                if ap is not None and not math.isnan(ap) and aq > 0.0:
                    asks.append((float(ap), float(aq)))
            events.append(
                {
                    "type": "book",
                    "recv_ts": float(rec["recv_ts"]),
                    "last_update_id": int(rec["last_update_id"]),
                    "bids": bids,
                    "asks": asks,
                }
            )

    for path in trade_files:
        df = pd.read_parquet(path)
        for rec in df.to_dict(orient="records"):
            events.append(
                {
                    "type": "trade",
                    "recv_ts": float(rec["recv_ts"]),
                    "trade_ts": float(rec["trade_ts"]),
                    "agg_id": int(rec["agg_id"]),
                    "price": float(rec["price"]),
                    "qty": float(rec["qty"]),
                    "is_buyer_maker": bool(rec["is_buyer_maker"]),
                }
            )

    events.sort(key=lambda e: e["recv_ts"])
    return events


def build_features_from_parquet(data_dir: str | Path) -> pd.DataFrame:
    """Replay recorded Parquet events through FeaturePipeline and attach causal future target."""
    events = load_parquet_events(data_dir)
    if not events:
        return pd.DataFrame()

    pipe = FeaturePipeline()
    rows: list[dict[str, Any]] = []
    for ev in events:
        rows.extend(pipe.on_event(ev))

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).drop_duplicates(subset=["sec"]).sort_values("sec").reset_index(drop=True)
    mids = list(zip(df["sec"].astype(int).tolist(), df["mid"].astype(float).tolist()))
    sec_to_idx = {sec: idx for idx, sec in enumerate(df["sec"].astype(int).tolist())}

    targets_rv: list[float | None] = []
    for sec in df["sec"].astype(int).tolist():
        # Slice nearby candidates quickly around sec..sec+30
        idx = sec_to_idx[sec]
        candidates = mids[idx : idx + 35]
        targets_rv.append(compute_future_rv30(candidates, sec))

    df["target_rv30"] = targets_rv
    df["target_log_rv30"] = df["target_rv30"].apply(
        lambda v: math.log(v + 1e-8) if v is not None and not pd.isna(v) else float("nan")
    )
    return df
