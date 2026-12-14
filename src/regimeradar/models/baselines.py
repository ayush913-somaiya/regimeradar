"""Causal baseline forecasters (Persistence and EWMA) for log 30s realized volatility."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping

import numpy as np

from regimeradar.features.volatility import VOL_EPS


def rv_to_log(rv: float) -> float:
    """Convert realized volatility to log(RV + eps)."""
    return math.log(max(rv, 0.0) + VOL_EPS)


def log_to_rv(log_rv: float) -> float:
    """Convert log(RV + eps) back to realized volatility."""
    return max(math.exp(log_rv) - VOL_EPS, 0.0)


def pinball_loss(y_true: float, y_pred: float, alpha: float) -> float:
    """Pinball (quantile) loss for quantile level `alpha` in (0, 1)."""
    diff = y_true - y_pred
    return max(alpha * diff, (alpha - 1.0) * diff)


class QuantileBandEstimator:
    """Causal rolling empirical quantile offsets around a point forecast."""

    def __init__(self, maxlen: int = 360, default_half_width: float = 0.45) -> None:
        self._residuals: deque[float] = deque(maxlen=maxlen)
        self.default_half_width = default_half_width

    def update(self, y_true: float, y_pred_q50: float) -> None:
        """Record a resolved residual strictly after its target time."""
        self._residuals.append(y_true - y_pred_q50)

    def band(self, q50: float) -> dict[str, float]:
        """Return non-crossing (q10, q50, q90) estimates in log RV space."""
        if len(self._residuals) >= 10:
            arr = np.asarray(self._residuals, dtype=float)
            lo = float(np.quantile(arr, 0.10))
            hi = float(np.quantile(arr, 0.90))
            q10, q50_adj, q90 = sorted((q50 + lo, q50, q50 + hi))
            return {"q10": q10, "q50": q50_adj, "q90": q90}
        return {
            "q10": q50 - self.default_half_width,
            "q50": q50,
            "q90": q50 + self.default_half_width,
        }


class PersistenceForecaster:
    """Forecasts future log(RV30) as current log(RV30) plus causal residual bands."""

    name = "persistence"

    def __init__(self) -> None:
        self._bands = QuantileBandEstimator()

    def predict(self, features: Mapping[str, float]) -> dict[str, float]:
        q50 = rv_to_log(features.get("rv_30s", 0.0))
        return self._bands.band(q50)

    def update(self, y_true: float, y_pred_q50: float) -> None:
        self._bands.update(y_true, y_pred_q50)


class EwmaForecaster:
    """Forecasts future log(RV30) from causal EWMA 30s volatility."""

    name = "ewma"

    def __init__(self) -> None:
        self._bands = QuantileBandEstimator()

    def predict(self, features: Mapping[str, float]) -> dict[str, float]:
        q50 = rv_to_log(features.get("ewma_vol", 0.0))
        return self._bands.band(q50)

    def update(self, y_true: float, y_pred_q50: float) -> None:
        self._bands.update(y_true, y_pred_q50)
