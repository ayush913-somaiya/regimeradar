"""LightGBM quantile forecaster (q10, q50, q90) on log(RV30) with non-crossing."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import numpy as np

LGBM_FEATURE_COLS = [
    "spread_bps",
    "imbalance_5",
    "imbalance_10",
    "imbalance_20",
    "abs_imbalance_10",
    "depth_bid_5bps",
    "depth_ask_5bps",
    "depth_bid_10bps",
    "depth_ask_10bps",
    "depth_bid_25bps",
    "depth_ask_25bps",
    "depth_thinning_rate",
    "microprice_offset_bps",
    "trade_count_5s",
    "trade_count_30s",
    "trade_count_300s",
    "signed_vol_5s",
    "signed_vol_30s",
    "trade_intensity_ratio",
    "log_trade_intensity",
    "rv_10s",
    "rv_30s",
    "rv_60s",
    "rv_300s",
    "ewma_vol",
    "log_rv_10s",
    "log_rv_30s",
    "hmm_p_calm",
    "hmm_p_active",
    "hmm_p_flash",
]


class LGBMQuantileForecaster:
    """Predicts q10, q50, q90 of future log(RV30) and sorts quantiles to prevent crossing."""

    name = "lgbm"

    def __init__(
        self,
        models: dict[float, Any],
        feature_cols: list[str] | None = None,
        trained_hours: float = 0.0,
    ) -> None:
        self.models = models
        self.feature_cols = feature_cols or list(LGBM_FEATURE_COLS)
        self.trained_hours = float(trained_hours)

    def predict(self, features: Mapping[str, float]) -> dict[str, float]:
        row = np.array([[float(features.get(c, 0.0)) for c in self.feature_cols]], dtype=float)
        row = np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)
        raw_q10 = float(self.models[0.1].predict(row)[0])
        raw_q50 = float(self.models[0.5].predict(row)[0])
        raw_q90 = float(self.models[0.9].predict(row)[0])
        q10, q50, q90 = sorted((raw_q10, raw_q50, raw_q90))
        return {"q10": q10, "q50": q50, "q90": q90}

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "models": self.models,
                "feature_cols": self.feature_cols,
                "trained_hours": self.trained_hours,
            },
            out,
        )
        return out

    @classmethod
    def load(cls, path: str | Path) -> LGBMQuantileForecaster:
        payload = joblib.load(path)
        return cls(
            models=payload["models"],
            feature_cols=payload.get("feature_cols"),
            trained_hours=payload.get("trained_hours", 0.0),
        )
