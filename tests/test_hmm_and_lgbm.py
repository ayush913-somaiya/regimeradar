"""Tests for causal HMM forward filter and non-crossing LightGBM quantiles."""

from __future__ import annotations

import math

import numpy as np
from sklearn.preprocessing import StandardScaler

from regimeradar.models.hmm_regime import HMM_FEATURE_COLS, OnlineHMMRegimeFilter
from regimeradar.models.lgbm_quantile import LGBM_FEATURE_COLS, LGBMQuantileForecaster


def test_hmm_forward_filter_is_strictly_causal() -> None:
    """Appending arbitrary future observations must not change filtered probs at time t."""
    scaler = StandardScaler()
    rng = np.random.default_rng(7)
    train_x = rng.normal(0.0, 1.0, size=(50, len(HMM_FEATURE_COLS)))
    scaler.fit(train_x)

    startprob = np.array([0.7, 0.2, 0.1])
    transmat = np.array(
        [
            [0.90, 0.08, 0.02],
            [0.15, 0.75, 0.10],
            [0.05, 0.20, 0.75],
        ]
    )
    means = np.array(
        [
            [-1.0, -0.5, -0.5, -0.5, -0.5],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [1.5, 1.0, 1.0, 1.0, 1.0],
        ]
    )
    covars = np.ones_like(means) * 0.5

    seq_short = [
        {c: float(rng.normal()) for c in HMM_FEATURE_COLS}
        for _ in range(15)
    ]
    seq_long = list(seq_short) + [
        {c: 10.0 for c in HMM_FEATURE_COLS}
        for _ in range(25)
    ]

    f1 = OnlineHMMRegimeFilter(startprob, transmat, means, covars, scaler)
    out1 = [f1.step(row)["probs"] for row in seq_short]

    f2 = OnlineHMMRegimeFilter(startprob, transmat, means, covars, scaler)
    out2 = [f2.step(row)["probs"] for row in seq_long]

    for p1, p2 in zip(out1, out2[: len(seq_short)]):
        for state in ("Calm", "Active", "Flash"):
            assert math.isclose(p1[state], p2[state], rel_tol=1e-12, abs_tol=1e-12)


class _DummyConstRegressor:
    def __init__(self, val: float) -> None:
        self.val = val

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.val, dtype=float)


def test_lgbm_sorts_crossing_quantiles() -> None:
    model = LGBMQuantileForecaster(
        models={
            0.1: _DummyConstRegressor(-7.0),
            0.5: _DummyConstRegressor(-8.5),
            0.9: _DummyConstRegressor(-9.2),
        },
        feature_cols=LGBM_FEATURE_COLS,
    )
    pred = model.predict({c: 0.0 for c in LGBM_FEATURE_COLS})
    assert pred["q10"] <= pred["q50"] <= pred["q90"]
    assert pred == {"q10": -9.2, "q50": -8.5, "q90": -7.0}
