"""Causal 1-second mid-price log returns, realized volatility, and EWMA volatility."""

from __future__ import annotations

import math
from collections import deque

VOL_EPS = 1e-8


class VolatilityTracker:
    """Maintains 1-second mid-price log returns and rolling realized/EWMA volatility."""

    def __init__(self, ewma_lambda: float = 0.94, max_history: int = 300) -> None:
        self.ewma_lambda = ewma_lambda
        self._returns: deque[tuple[int, float]] = deque(maxlen=max_history)
        self._last_mid: float | None = None
        self._last_sec: int | None = None
        self._ewma_var: float | None = None

    def step(self, sec_ts: int, mid: float) -> dict[str, float]:
        """Advance to integer second `sec_ts` with observed `mid` and compute causal RV."""
        if mid <= 0.0:
            return self._current_metrics(sec_ts, 0.0)

        log_ret = 0.0
        if self._last_mid is not None and self._last_mid > 0.0:
            log_ret = math.log(mid / self._last_mid)
            self._returns.append((sec_ts, log_ret))
            if self._ewma_var is None:
                self._ewma_var = log_ret * log_ret
            else:
                self._ewma_var = (
                    self.ewma_lambda * self._ewma_var
                    + (1.0 - self.ewma_lambda) * (log_ret * log_ret)
                )

        self._last_mid = mid
        self._last_sec = sec_ts
        return self._current_metrics(sec_ts, log_ret)

    def _window_rv(self, sec_ts: int, window_sec: int) -> float:
        cutoff = sec_ts - window_sec
        sq = [r * r for t, r in self._returns if cutoff < t <= sec_ts]
        if len(sq) < 2:
            return 0.0
        # Scale RMS to the full window_sec so warm-up windows stay on the same 30s/60s scale
        return math.sqrt((sum(sq) / len(sq)) * window_sec)

    def _current_metrics(self, sec_ts: int, log_ret: float) -> dict[str, float]:
        rv10 = self._window_rv(sec_ts, 10)
        rv30 = self._window_rv(sec_ts, 30)
        rv60 = self._window_rv(sec_ts, 60)
        rv300 = self._window_rv(sec_ts, 300)
        ewma_vol = math.sqrt(30.0 * self._ewma_var) if self._ewma_var is not None else 0.0
        return {
            "log_ret_1s": log_ret,
            "rv_10s": rv10,
            "rv_30s": rv30,
            "rv_60s": rv60,
            "rv_300s": rv300,
            "ewma_vol": ewma_vol,
            "log_rv_10s": math.log(rv10 + VOL_EPS),
            "log_rv_30s": math.log(rv30 + VOL_EPS),
        }
