"""Tests for River adaptive regressor and rolling SplitConformalBand."""

from __future__ import annotations

import numpy as np

from regimeradar.models.conformal import SplitConformalBand
from regimeradar.models.river_adaptive import RIVER_FEATURE_COLS, RiverConformalForecaster


def test_split_conformal_band_achieves_approx_80pct_coverage() -> None:
    rng = np.random.default_rng(123)
    band = SplitConformalBand(alpha=0.20, maxlen=300)
    covered = 0
    n = 200
    for i in range(n):
        y = -8.5 + float(rng.normal(0.0, 0.3))
        pred = band.band(-8.5)
        if i >= 30 and pred["q10"] <= y <= pred["q90"]:
            covered += 1
        band.update(y, -8.5)
    cov_rate = covered / (n - 30)
    assert 0.68 <= cov_rate <= 0.92


def test_river_conformal_forecaster_learns_online() -> None:
    model = RiverConformalForecaster()
    rng = np.random.default_rng(42)
    for step in range(40):
        feats = {c: float(rng.normal()) for c in RIVER_FEATURE_COLS}
        feats["ewma_vol"] = 0.0002
        pred = model.predict(feats)
        assert pred["q10"] <= pred["q50"] <= pred["q90"]
        y_true = -8.2 + 0.1 * feats["log_rv_10s"]
        model.update(feats, y_true, pred["q50"])

    assert model.n_updates == 40
    # After 40 online updates, prediction should be near -8.2 rather than 0.0
    final_pred = model.predict({c: 0.0 for c in RIVER_FEATURE_COLS})
    assert -9.5 < final_pred["q50"] < -7.0
