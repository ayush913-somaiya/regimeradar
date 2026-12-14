# RegimeRadar

Real-time **BTC/USDT** order-book microstructure monitor, causal regime detector (3-state Hidden Markov Model with online forward filter), and short-horizon (`30s`) realized volatility quantile forecaster (`EWMA`, `Persistence`, `LightGBM`, and `River` + split-conformal bands).

> **Educational & Paper-Trading Disclaimer:** RegimeRadar is an educational research dashboard for market microstructure and short-horizon volatility modeling. It **never predicts price direction** and is **not** financial advice.

## Local Quickstart (`uv` + Python 3.11)

```bash
uv sync
```

### 1. Start the live dashboard, recorder, and auto-retrainer
By default, the FastAPI app records Parquet shards (`REGIMERADAR_ENABLE_RECORDER=1`) and retrains HMM + LightGBM every 60 minutes (`REGIMERADAR_AUTO_RETRAIN_MINUTES=60`):
```bash
uv run uvicorn regimeradar.api.main:app --host 0.0.0.0 --port 8000
```
Open:
- Live Radar: `http://localhost:8000/`
- Scoreboard & Reliability Plot: `http://localhost:8000/scoreboard.html`
- Health / Scoreboard API: `GET /api/health`, `GET /api/scoreboard`

If you want to run the recorder or training scripts standalone:
```bash
uv run python scripts/run_recorder.py
uv run python scripts/train_hmm.py
uv run python scripts/train_lgbm.py
uv run python scripts/retrain_hourly.py
```

### 2. Run tests
```bash
uv run pytest
```

## Deploy Online (Container Host + Optional Cloudflare)

The repository includes `Dockerfile`, `railway.toml`, `render.yaml`, and `fly.toml`.

### Option A: Single-container deploy (Railway / Render / Fly.io)
1. **Railway:** Connect `ayush913-somaiya/regimeradar` in Railway (`railway.toml` uses `Dockerfile`), optionally attach a volume at `/app/data`, and deploy.
2. **Render:** Create a Blueprint / Web Service from the repo (`render.yaml` configures Docker, `/app/data` persistent disk, and `BINANCE_WS_HOST=data-stream.binance.vision` for US regions).
3. **Fly.io:** Run `fly launch --no-deploy`, create volume `fly volumes create regimeradar_data --region sin --size 1`, and `fly deploy` (`fly.toml` defaults to `sin` where Binance works directly; HTTP 451 also falls back automatically to `data-stream.binance.vision`).

### Option B: Cloudflare Pages (`web/`) + Container Backend
1. Deploy the container backend on Railway / Render / Fly.io with env var:
   `REGIMERADAR_CORS_ORIGINS=https://your-project.pages.dev`
2. Set `window.REGIMERADAR_API_BASE = "https://your-backend-url"` in `web/config.js`.
3. In **Cloudflare Pages**, connect your GitHub repo with **Build output directory** = `web` (no build command needed).

## Honest Limitations
- **Short initial training window:** Early HMM and LightGBM models trained on a few minutes or hours of data are labeled `"Trained on X hours, retrains hourly"` in the UI. Keep recording and let hourly retraining accumulate more history.
- **Strict causality:** Features, HMM forward filtering, and 30s forecast resolution never use future observations. Every 1s forecast is scored against actual realized volatility 30 seconds later (`t+30s`).
