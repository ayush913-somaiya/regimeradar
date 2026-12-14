# RegimeRadar

Real-time **BTC/USDT** order-book microstructure monitor, causal regime detector (3-state Hidden Markov Model with online forward filter), and short-horizon (`30s`) realized volatility quantile forecaster (`EWMA`, `Persistence`, `LightGBM`, and `River` + split-conformal bands).

> **Educational & Paper-Trading Disclaimer:** RegimeRadar is an educational research dashboard for market microstructure and short-horizon volatility modeling. It **never predicts price direction** and is **not** financial advice.

## Quickstart (`uv` + Python 3.11)

```bash
uv sync
```

### 1. Record live Binance order-book + trade data
Leave the standalone Parquet recorder running to accumulate training history under `data/raw/`:
```bash
uv run python scripts/run_recorder.py
```
If `stream.binance.com:9443` returns HTTP 451 in your region, set:
```bash
# PowerShell:
$env:BINANCE_WS_HOST="data-stream.binance.vision"
# Bash:
export BINANCE_WS_HOST="data-stream.binance.vision"
```

### 2. Train HMM regimes + LightGBM quantile models
Once you have recorded Parquet shards (ideally 1–2+ hours):
```bash
uv run python scripts/train_hmm.py
uv run python scripts/train_lgbm.py
```
For hourly retraining with `.bak` rollback copies:
```bash
uv run python scripts/retrain_hourly.py
```

### 3. Start the live dashboard & API
```bash
uv run uvicorn regimeradar.api.main:app --host 0.0.0.0 --port 8000
```
Open:
- Live Radar: `http://localhost:8000/`
- Scoreboard & Reliability Plot: `http://localhost:8000/scoreboard.html`
- Health / Scoreboard API: `GET /api/health`, `GET /api/scoreboard`

### 4. Run tests
```bash
uv run pytest
```

## Honest Limitations
- **Short initial training window:** Early HMM and LightGBM models trained on a few minutes or hours of data are labeled `"Trained on X hours, retrains hourly"` in the UI. Keep `scripts/run_recorder.py` running and retrain as your dataset grows.
- **Strict causality:** Features, HMM forward filtering, and 30s forecast resolution never use future observations. Every 1s forecast is scored against actual realized volatility 30 seconds later (`t+30s`).
