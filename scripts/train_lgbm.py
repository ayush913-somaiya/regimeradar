"""Train LightGBM quantile models (q10, q50, q90) on log(RV30) with causal split & embargo."""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np

from regimeradar.engine.pipeline import build_features_from_parquet
from regimeradar.models.baselines import pinball_loss, rv_to_log
from regimeradar.models.hmm_regime import OnlineHMMRegimeFilter
from regimeradar.models.lgbm_quantile import LGBM_FEATURE_COLS, LGBMQuantileForecaster


def train_lgbm(data_dir: Path, hmm_path: Path, out_path: Path) -> LGBMQuantileForecaster:
    df = build_features_from_parquet(data_dir)
    if df.empty:
        raise RuntimeError(f"No recorded features found in {data_dir}")

    if hmm_path.exists():
        hmm_filt = OnlineHMMRegimeFilter.load(hmm_path)
        hmm_probs = hmm_filt.filter_sequence(df)
        for col in ("hmm_p_calm", "hmm_p_active", "hmm_p_flash"):
            df[col] = hmm_probs[col]
    else:
        df["hmm_p_calm"] = 0.34
        df["hmm_p_active"] = 0.33
        df["hmm_p_flash"] = 0.33

    df = df.dropna(subset=["target_log_rv30"]).reset_index(drop=True)
    # Subsample 1 row every 3 seconds to reduce overlapping-target autocorrelation
    sub = df.iloc[::3].reset_index(drop=True)
    if len(sub) < 30:
        raise RuntimeError(f"Need at least 30 subsampled rows (found {len(sub)}). Keep recording!")

    # Time-ordered split with 60-second embargo
    split_idx = int(len(sub) * 0.70)
    split_sec = int(sub.loc[split_idx, "sec"])
    train_df = sub[sub["sec"] <= split_sec].reset_index(drop=True)
    val_df = sub[sub["sec"] >= split_sec + 60].reset_index(drop=True)
    if len(val_df) < 5:
        # Fallback if recording is very short (< ~3 minutes): keep at least last 5 rows after 60s gap if possible
        train_df = sub[sub["sec"] <= int(sub["sec"].max()) - 65].reset_index(drop=True)
        val_df = sub[sub["sec"] >= int(train_df["sec"].max()) + 60].reset_index(drop=True)

    X_train = np.nan_to_num(train_df[LGBM_FEATURE_COLS].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    y_train = train_df["target_log_rv30"].to_numpy(dtype=float)

    models: dict[float, lgb.LGBMRegressor] = {}
    for alpha in (0.1, 0.5, 0.9):
        reg = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=120,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=max(5, min(15, len(train_df) // 5)),
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            verbose=-1,
        )
        reg.fit(X_train, y_train)
        models[alpha] = reg

    trained_hours = len(df) / 3600.0
    forecaster = LGBMQuantileForecaster(
        models=models,
        feature_cols=LGBM_FEATURE_COLS,
        trained_hours=trained_hours,
    )
    forecaster.save(out_path)

    if len(val_df) > 0:
        lgbm_losses: list[float] = []
        ewma_losses: list[float] = []
        covered: list[float] = []
        ewma_q50_preds = [rv_to_log(v) for v in val_df["ewma_vol"].tolist()]
        for rec, ewma_q50 in zip(val_df.to_dict(orient="records"), ewma_q50_preds):
            y = float(rec["target_log_rv30"])
            pred = forecaster.predict(rec)
            l10 = pinball_loss(y, pred["q10"], 0.1)
            l50 = pinball_loss(y, pred["q50"], 0.5)
            l90 = pinball_loss(y, pred["q90"], 0.9)
            lgbm_losses.append((l10 + l50 + l90) / 3.0)
            covered.append(1.0 if pred["q10"] <= y <= pred["q90"] else 0.0)

            el10 = pinball_loss(y, ewma_q50 - 0.45, 0.1)
            el50 = pinball_loss(y, ewma_q50, 0.5)
            el90 = pinball_loss(y, ewma_q50 + 0.45, 0.9)
            ewma_losses.append((el10 + el50 + el90) / 3.0)

        print(
            f"Validation (n={len(val_df)}, 60s embargo): "
            f"LGBM pinball={np.mean(lgbm_losses):.4f}, "
            f"EWMA pinball={np.mean(ewma_losses):.4f}, "
            f"80% coverage={np.mean(covered)*100:.1f}%"
        )
    print(f"Saved LightGBM quantile model to {out_path} (trained_hours={trained_hours:.3f})")
    return forecaster


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LightGBM quantile models on recorded Parquet.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--hmm-path", type=Path, default=Path("artifacts/hmm_regime.joblib"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/lgbm_quantile.joblib"))
    args = parser.parse_args()
    train_lgbm(args.data_dir, args.hmm_path, args.out)


if __name__ == "__main__":
    main()
