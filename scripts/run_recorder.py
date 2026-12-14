"""Standalone runner for recording live Binance BTCUSDT depth20 + aggTrade to Parquet."""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
from pathlib import Path

from regimeradar.ingest.binance_ws import stream_events
from regimeradar.ingest.recorder import ParquetRecorder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_recorder")


async def run(data_dir: Path, flush_interval: float) -> None:
    recorder = ParquetRecorder(data_dir=data_dir, flush_interval=flush_interval)
    stop_event = asyncio.Event()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    logger.info("Starting RegimeRadar Parquet recorder -> %s (flush every %.0fs)", data_dir, flush_interval)
    try:
        async for event in stream_events(stop_event=stop_event):
            recorder.add_event(event)
            if stop_event.is_set():
                break
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        recorder.flush()
        logger.info(
            "Recorder stopped. Total saved: books=%d, trades=%d",
            recorder.total_books,
            recorder.total_trades,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Record Binance BTCUSDT WS data to Parquet.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--flush-interval", type=float, default=60.0)
    args = parser.parse_args()
    try:
        asyncio.run(run(args.data_dir, args.flush_interval))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
