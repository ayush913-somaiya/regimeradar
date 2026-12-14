"""Tests for Binance WS parsing and Parquet recording."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

from regimeradar.ingest.binance_ws import build_stream_url, parse_combined_message
from regimeradar.ingest.recorder import ParquetRecorder


def test_parse_combined_book_and_trade() -> None:
    book_raw = (
        b'{"stream":"btcusdt@depth20@100ms","data":{"lastUpdateId":123,'
        b'"bids":[["90000.0","1.5"],["89999.0","2.0"]],'
        b'"asks":[["90001.0","0.5"]]}}'
    )
    book = parse_combined_message(book_raw, recv_ts=1000.0)
    assert book is not None
    assert book["type"] == "book"
    assert book["recv_ts"] == 1000.0
    assert book["bids"][0] == (90000.0, 1.5)
    assert book["asks"][0] == (90001.0, 0.5)

    trade_raw = (
        b'{"stream":"btcusdt@aggTrade","data":{"e":"aggTrade","a":999,'
        b'"p":"90000.5","q":"0.25","T":1700000000123,"m":true}}'
    )
    trade = parse_combined_message(trade_raw, recv_ts=1000.1)
    assert trade is not None
    assert trade["type"] == "trade"
    assert trade["price"] == 90000.5
    assert trade["qty"] == 0.25
    assert trade["is_buyer_maker"] is True


def test_build_stream_url_respects_host() -> None:
    url = build_stream_url(host="data-stream.binance.vision")
    assert url.startswith("wss://data-stream.binance.vision/stream?streams=")


def test_parquet_recorder_flush(tmp_path: Path) -> None:
    rec = ParquetRecorder(data_dir=tmp_path, flush_interval=60.0)
    rec.add_event(
        {
            "type": "book",
            "recv_ts": 1700000000.0,
            "last_update_id": 1,
            "bids": [(90000.0, 1.0)],
            "asks": [(90001.0, 2.0)],
        }
    )
    rec.add_event(
        {
            "type": "trade",
            "recv_ts": 1700000000.5,
            "trade_ts": 1700000000.4,
            "agg_id": 10,
            "price": 90000.5,
            "qty": 0.1,
            "is_buyer_maker": False,
        }
    )
    book_path, trade_path = rec.flush()
    assert book_path is not None and book_path.exists()
    assert trade_path is not None and trade_path.exists()

    books_tbl = pq.read_table(book_path)
    assert books_tbl.num_rows == 1
    assert "bid_p0" in books_tbl.column_names
    assert "ask_q19" in books_tbl.column_names

    trades_tbl = pq.read_table(trade_path)
    assert trades_tbl.num_rows == 1
    assert trades_tbl.column("price").to_pylist() == [90000.5]
