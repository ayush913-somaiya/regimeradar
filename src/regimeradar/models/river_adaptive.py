"""Online River HoeffdingAdaptiveTreeRegressor wrapped with a rolling conformal band."""

from __future__ import annotations

from collections.abc import Mapping

from river import tree

from regimeradar.models.baselines import rv_to_log
from regimeradar.models.conformal import SplitConformalBand

RIVER_FEATURE_COLS = [
    "spread_bps",
    "imbalance_5",
    "imbalance_10",
    "abs_imbalance_10",
    "depth_thinning_rate",
    "microprice_offset_bps",
    "trade_count_5s",
    "trade_count_30s",
    "trade_intensity_ratio",
    "log_rv_10s",
    "log_rv_30s",
    "ewma_vol",
    "hmm_p_calm",
    "hmm_p_active",
    "hmm_p_flash",
]


class RiverConformalForecaster:
    """Learns online from resolved 30s outcomes and produces conformal q10/q50/q90 bands."""

    name = "river"

    def __init__(self, feature_cols: list[str] | None = None) -> None:
        self.feature_cols = feature_cols or list(RIVER_FEATURE_COLS)
        self.model = tree.HoeffdingAdaptiveTreeRegressor(
            grace_period=20,
            leaf_prediction="mean",
            seed=42,
        )
        self.conformal = SplitConformalBand(alpha=0.20, maxlen=360, default_half_width=0.45)
        self.n_updates = 0

    def _extract_x(self, features: Mapping[str, float]) -> dict[str, float]:
        return {col: float(features.get(col, 0.0)) for col in self.feature_cols}

    def predict(self, features: Mapping[str, float]) -> dict[str, float]:
        if self.n_updates < 5:
            q50 = rv_to_log(features.get("ewma_vol", 0.0))
        else:
            x = self._extract_x(features)
            pred = self.model.predict_one(x)
            q50 = float(pred) if pred is not None else rv_to_log(features.get("ewma_vol", 0.0))
        return self.conformal.band(q50)

    def update(self, features: Mapping[str, float], y_true: float, y_pred_q50: float) -> None:
        x = self._extract_x(features)
        self.conformal.update(y_true, y_pred_q50)
        self.model.learn_one(x, float(y_true))
        self.n_updates += 1
