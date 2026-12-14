"""Parquet recorder for raw Binance top-20 order book snapshots and aggTrades."""

from __future__ import annotations

import datetime as dt
import logging
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

DEPTH_LEVELS = 20


def flatten_book_event(event: dict[str, Any]) -> dict[str, Any]:
    """Flatten a normalized book event into fixed bid/ask level columns."""
    row: dict[str, Any] = {
        "recv_ts": float(event["recv_ts"]),
        "last_update_id": int(event["last_update_id"]),
    }
    bids = event.get("bids", [])
    asks = event.get("asks", [])
    for idx in range(DEPTH_LEVELS):
        if idx < len(bids):
            row[f"bid_p{idx}"] = float(bids[idx][0])
            row[f"bid_q{idx}"] = float(bids[idx][1])
        else:
            row[f"bid_p{idx}"] = float("nan")
            row[f"bid_q{idx}"] = 0.0

        if idx < len(asks):
            row[f"ask_p{idx}"] = float(asks[idx][0])
            row[f"ask_q{idx}"] = float(asks[idx][1])
        else:
            row[f"ask_p{idx}"] = float("nan")
            row[f"ask_q{idx}"] = 0.0
    return row


class ParquetRecorder:
    """Buffer book and trade events and flush Parquet shards every flush_interval seconds."""

    def __init__(self, data_dir: str | Path = "data/raw", flush_interval: float = 60.0) -> None:
        self.data_dir = Path(data_dir)
        self.flush_interval = flush_interval
        self._book_buffer: list[dict[str, Any]] = []
        self._trade_buffer: list[dict[str, Any]] = []
        self._last_flush_ts = time.monotonic()
        self._hour_counters: dict[tuple[str, int], int] = {}
        self.total_books = 0
        self.total_trades = 0

    def add_event(self, event: dict[str, Any]) -> bool:
        """Append an event and flush if the flush interval has elapsed. Returns True if flushed."""
        etype = event.get("type")
        if etype == "book":
            self._book_buffer.append(flatten_book_event(event))
        elif etype == "trade":
            self._trade_buffer.append(
                {
                    "recv_ts": float(event["recv_ts"]),
                    "trade_ts": float(event["trade_ts"]),
                    "agg_id": int(event["agg_id"]),
                    "price": float(event["price"]),
                    "qty": float(event["qty"]),
                    "is_buyer_maker": bool(event["is_buyer_maker"]),
                }
            )
        if time.monotonic() - self._last_flush_ts >= self.flush_interval:
            self.flush()
            return True
        return False

    def _next_prefix(self, now_utc: dt.datetime) -> tuple[Path, str]:
        date_str = now_utc.strftime("%Y-%m-%d")
        hour = now_utc.hour
        key = (date_str, hour)
        idx = self._hour_counters.get(key, 0)
        day_dir = self.data_dir / date_str
        day_dir.mkdir(parents=True, exist_ok=True)
        # Avoid overwriting files across restarts in the same hour
        while (
            (day_dir / f"{hour:02d}-{idx:04d}_books.parquet").exists()
            or (day_dir / f"{hour:02d}-{idx:04d}_trades.parquet").exists()
        ):
            idx += 1
        self._hour_counters[key] = idx + 1
        return day_dir, f"{hour:02d}-{idx:04d}"

    def flush(self) -> tuple[Path | None, Path | None]:
        """Write buffered book and trade rows to Parquet files."""
        self._last_flush_ts = time.monotonic()
        if not self._book_buffer and not self._trade_buffer:
            return None, None

        now_utc = dt.datetime.now(dt.timezone.utc)
        day_dir, prefix = self._next_prefix(now_utc)
        book_path: Path | None = None
        trade_path: Path | None = None

        if self._book_buffer:
            book_path = day_dir / f"{prefix}_books.parquet"
            table = pa.Table.from_pylist(self._book_buffer)
            pq.write_table(table, book_path, compression="snappy")
            self.total_books += len(self._book_buffer)
            self._book_buffer.clear()

        if self._trade_buffer:
            trade_path = day_dir / f"{prefix}_trades.parquet"
            table = pa.Table.from_pylist(self._trade_buffer)
            pq.write_table(table, trade_path, compression="snappy")
            self.total_trades += len(self._trade_buffer)
            self._trade_buffer.clear()

        logger.info(
            "Flushed Parquet shard %s (total books=%d, trades=%d)",
            prefix,
            self.total_books,
            self.total_trades,
        )
        return book_path, trade_path
