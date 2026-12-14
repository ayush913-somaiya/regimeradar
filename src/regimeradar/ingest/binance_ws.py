"""Async Binance combined WebSocket client with watchdog and exponential backoff."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import AsyncIterator
from typing import Any

import orjson
import websockets

logger = logging.getLogger(__name__)

DEFAULT_STREAMS = "btcusdt@depth20@100ms/btcusdt@aggTrade"
DEFAULT_WS_HOST = "stream.binance.com:9443"
FALLBACK_WS_HOST = "data-stream.binance.vision"


def build_stream_url(
    host: str | None = None,
    streams: str = DEFAULT_STREAMS,
) -> str:
    """Build the Binance combined WebSocket URL from host and stream names."""
    resolved_host = (host or os.getenv("BINANCE_WS_HOST") or DEFAULT_WS_HOST).strip()
    if resolved_host.startswith(("wss://", "ws://")):
        base = resolved_host.rstrip("/")
    else:
        base = f"wss://{resolved_host.rstrip('/')}"
    return f"{base}/stream?streams={streams}"


def parse_combined_message(raw: bytes | str, recv_ts: float | None = None) -> dict[str, Any] | None:
    """Parse a Binance combined stream payload into a normalized book or trade event."""
    ts = time.time() if recv_ts is None else recv_ts
    payload = orjson.loads(raw)
    stream = payload.get("stream", "")
    data = payload.get("data", payload)

    if "depth" in stream or ("bids" in data and "asks" in data):
        bids = [(float(p), float(q)) for p, q in data.get("bids", [])[:20]]
        asks = [(float(p), float(q)) for p, q in data.get("asks", [])[:20]]
        return {
            "type": "book",
            "recv_ts": ts,
            "last_update_id": int(data.get("lastUpdateId", 0)),
            "bids": bids,
            "asks": asks,
        }

    if "aggTrade" in stream or data.get("e") == "aggTrade":
        return {
            "type": "trade",
            "recv_ts": ts,
            "trade_ts": float(data["T"]) / 1000.0,
            "agg_id": int(data["a"]),
            "price": float(data["p"]),
            "qty": float(data["q"]),
            "is_buyer_maker": bool(data["m"]),
        }

    return None


async def stream_events(
    host: str | None = None,
    streams: str = DEFAULT_STREAMS,
    watchdog_timeout: float = 5.0,
    initial_backoff: float = 1.0,
    max_backoff: float = 30.0,
    stop_event: asyncio.Event | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Yield normalized Binance book and trade events with auto-reconnect and watchdog."""
    active_host = (host or os.getenv("BINANCE_WS_HOST") or DEFAULT_WS_HOST).strip()
    proxy_cfg = os.getenv("BINANCE_WS_PROXY") or None
    backoff = initial_backoff

    while stop_event is None or not stop_event.is_set():
        url = build_stream_url(host=active_host, streams=streams)
        try:
            logger.info("Connecting to Binance WS: %s", url)
            async with websockets.connect(
                url,
                open_timeout=10.0,
                ping_interval=20.0,
                ping_timeout=20.0,
                proxy=proxy_cfg,
                max_size=2**20,
            ) as ws:
                logger.info("Connected to Binance WS")
                backoff = initial_backoff
                while stop_event is None or not stop_event.is_set():
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=watchdog_timeout)
                    except TimeoutError:
                        logger.warning(
                            "Watchdog timeout (%.1fs without message); reconnecting",
                            watchdog_timeout,
                        )
                        break
                    event = parse_combined_message(raw)
                    if event is not None:
                        yield event
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if stop_event is not None and stop_event.is_set():
                break
            if "451" in str(exc) and active_host == DEFAULT_WS_HOST and not os.getenv("BINANCE_WS_HOST"):
                logger.warning("Binance HTTP 451 on %s; switching to %s", active_host, FALLBACK_WS_HOST)
                active_host = FALLBACK_WS_HOST
                continue
            logger.warning("Binance WS error (%s); reconnecting in %.1fs", exc, backoff)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2.0, max_backoff)
