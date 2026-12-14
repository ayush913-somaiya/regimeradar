# RegimeRadar Technical Specification (MVP)

> **Disclaimer:** RegimeRadar is an educational and paper-trading research tool for market microstructure and short-horizon realized volatility modeling. It does **not** predict price direction and is **not** financial advice.

## 1. Scope & Design Constraints
- **Asset:** Binance Spot `BTCUSDT` (`btcusdt@depth20@100ms` + `btcusdt@aggTrade`).
- **Target:** `log(RV30 + eps)` where `RV30` is 30-second annualized or unannualized realized volatility computed strictly from 1-second mid-price log returns over `(t, t + 30s]`. Specifically, we define `RV_w(t)` as the root-sum-of-squares (or RMS) of 1-second mid-price log returns over the window of `w` seconds (`sqrt(sum(r_i^2))` over `w` 1-second intervals, stored as positive volatility in log-return units and also displayed in bps).
- **Strict Causality:** No feature, regime inference, or model may use future observations.
  - HMM regime probabilities use the **online forward filter** `alpha_t = normalize((alpha_{t-1} @ A) * emission_t)` — never Viterbi / `predict()` on live data.
  - Training uses time-ordered splits with a 60-second embargo and subsampling (1 row per 3s) to limit overlap leakage.

## 2. Data Pipeline
1. **Ingest (`ingest/binance_ws.py`)**: Combined WebSocket stream with auto-reconnect (exponential backoff) and 5s watchdog timeout. Emits normalized `book` and `trade` events stamped with local `recv_ts`.
2. **Recorder (`ingest/recorder.py`)**: Buffers events and flushes Parquet files every 60 seconds under `data/raw/YYYY-MM-DD/HH-<n>_books.parquet` and `HH-<n>_trades.parquet`.
3. **Feature Engine (`features/`, `engine/pipeline.py`)**:
   - Book features: `mid`, `spread_bps`, `imbalance_5`, `imbalance_10`, `imbalance_20`, `depth_bid_5bps`, `depth_ask_5bps`, `depth_bid_10bps`, `depth_ask_10bps`, `depth_bid_25bps`, `depth_ask_25bps`, `microprice_offset_bps`, `depth_thinning_rate`.
   - Trade features: `trade_count_5s`, `trade_count_30s`, `trade_count_300s`, `signed_vol_5s`, `signed_vol_30s`, `trade_intensity_ratio`.
   - Volatility features: 1s log returns, `rv_10s`, `rv_30s`, `rv_60s`, `rv_300s`, `ewma_vol`.
4. **Models (`models/`)**:
   - **Baselines:** Persistence (`log RV30(t)`) and EWMA volatility forecaster.
   - **HMM Regime (`hmm_regime.py`):** 3-state `GaussianHMM` (Calm / Active / Flash) ordered by mean volatility, inferred via causal forward filter.
   - **LightGBM Quantile (`lgbm_quantile.py`):** `q10`, `q50`, `q90` quantile regressors on `log(RV30_future)`, non-crossing enforced via sorting.
   - **River Adaptive + Conformal (`river_adaptive.py`, `conformal.py`):** `HoeffdingAdaptiveTreeRegressor` updated online when `t+30s` resolves, wrapped with rolling empirical conformal 80% interval.
5. **Live Scoring (`engine/labeler.py`)**: Every 1s forecast is persisted in SQLite (`forecasts` table) and resolved 30s later with actual `rv30`, spike label (`actual_rv30 > trailing_1h_p80`), and pinball losses (`q10`, `q50`, `q90`).

## 3. Section 10 — WebSocket JSON Schema (`/ws`)

### `tick` (4 Hz)
```json
{
  "type": "tick",
  "ts": 1700000000.25,
  "mid": 90000.5,
  "spread_bps": 0.11,
  "imbalance_5": 0.18,
  "imbalance_10": 0.12,
  "imbalance_20": 0.09,
  "microprice_offset_bps": 0.03,
  "bids": [[90000.0, 1.25], ...],
  "asks": [[90001.0, 0.80], ...]
}
```

### `forecast` (1 Hz)
```json
{
  "type": "forecast",
  "ts": 1700000001.0,
  "rv_10s": 0.00012,
  "rv_30s": 0.00021,
  "rv_60s": 0.00030,
  "ewma_vol": 0.00020,
  "spike_threshold": 0.00035,
  "regime": {
    "state": "Calm",
    "probs": {"Calm": 0.85, "Active": 0.13, "Flash": 0.02},
    "source": "hmm",
    "trained_hours": 1.5
  },
  "models": {
    "persistence": {"q10": -8.9, "q50": -8.5, "q90": -8.1},
    "ewma": {"q10": -8.8, "q50": -8.45, "q90": -8.1},
    "lgbm": {"q10": -8.7, "q50": -8.35, "q90": -7.9},
    "river": {"q10": -8.75, "q50": -8.38, "q90": -8.0}
  },
  "game": {
    "round_id": 42,
    "phase": "open",
    "seconds_left": 3.4,
    "spike_prob_hint": null
  }
}
```

### `resolved` (1 Hz when a 30s-old forecast resolves)
```json
{
  "type": "resolved",
  "forecast_ts": 1699999971.0,
  "resolved_ts": 1700000001.0,
  "actual_rv30": 0.00024,
  "actual_log_rv30": -8.33,
  "is_spike": false,
  "scoreboard": {...}
}
```
