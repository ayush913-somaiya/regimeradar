"""Rolling trade-flow features over 5s, 30s, and 300s windows."""

from __future__ import annotations

import math
from collections import deque


class TradeWindowTracker:
    """Strictly causal rolling tracker of aggTrade counts, signed volume, and intensity."""

    def __init__(self, max_window_sec: float = 300.0) -> None:
        self.max_window_sec = max_window_sec
        # Each item: (recv_ts, qty, signed_qty, notional_usd)
        self._trades: deque[tuple[float, float, float, float]] = deque()

    def add_trade(self, recv_ts: float, price: float, qty: float, is_buyer_maker: bool) -> None:
        """Record an aggTrade event. Buyer-maker means seller-initiated (-qty)."""
        signed_qty = -qty if is_buyer_maker else qty
        self._trades.append((recv_ts, qty, signed_qty, price * qty))
        self._prune(recv_ts)

    def _prune(self, now_ts: float) -> None:
        cutoff = now_ts - self.max_window_sec
        while self._trades and self._trades[0][0] < cutoff:
            self._trades.popleft()

    def compute(self, now_ts: float) -> dict[str, float]:
        """Compute trade-flow features using only trades with timestamp <= now_ts."""
        self._prune(now_ts)
        c5 = 0
        c30 = 0
        c300 = 0
        sv5 = 0.0
        sv30 = 0.0
        vol30 = 0.0

        t5 = now_ts - 5.0
        t30 = now_ts - 30.0
        t300 = now_ts - 300.0

        for ts, qty, sqty, usd in self._trades:
            if ts > now_ts:
                continue
            if ts >= t300:
                c300 += 1
                if ts >= t30:
                    c30 += 1
                    sv30 += sqty
                    vol30 += usd
                    if ts >= t5:
                        c5 += 1
                        sv5 += sqty

        rate_5s = c5 / 5.0
        rate_300s = max(c300 / 300.0, 0.1)
        intensity_ratio = rate_5s / rate_300s

        return {
            "trade_count_5s": float(c5),
            "trade_count_30s": float(c30),
            "trade_count_300s": float(c300),
            "signed_vol_5s": sv5,
            "signed_vol_30s": sv30,
            "trade_notional_30s": vol30,
            "trade_intensity_ratio": intensity_ratio,
            "log_trade_intensity": math.log1p(c5),
        }
