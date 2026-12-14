"""Rolling empirical split-conformal prediction interval estimator."""

from __future__ import annotations

from collections import deque

import numpy as np


class SplitConformalBand:
    """Rolling window of absolute residuals yielding an empirical (1 - alpha) interval."""

    def __init__(
        self,
        alpha: float = 0.20,
        maxlen: int = 360,
        default_half_width: float = 0.45,
    ) -> None:
        self.alpha = alpha
        self.default_half_width = default_half_width
        self._abs_residuals: deque[float] = deque(maxlen=maxlen)

    def update(self, y_true: float, y_pred: float) -> None:
        """Record |y_true - y_pred| after the forecast resolves."""
        self._abs_residuals.append(abs(float(y_true) - float(y_pred)))

    def radius(self) -> float:
        """Finite-sample conformal quantile radius."""
        n = len(self._abs_residuals)
        if n < 10:
            return self.default_half_width
        q_level = min(1.0, (1.0 - self.alpha) * (n + 1) / n)
        arr = np.asarray(self._abs_residuals, dtype=float)
        return float(np.quantile(arr, q_level))

    def band(self, y_pred: float) -> dict[str, float]:
        r = self.radius()
        return {
            "q10": float(y_pred) - r,
            "q50": float(y_pred),
            "q90": float(y_pred) + r,
        }
