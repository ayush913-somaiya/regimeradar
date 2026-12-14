"""Shared training and hourly retraining routines for HMM and LightGBM models."""

from __future__ import annotations

import shutil
from pathlib import Path

import lightgbm as lgb
import numpy as np
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

from regimeradar.engine.pipeline import build_features_from_parquet
from regimeradar.models.baselines import pinball_loss, rv_to_log
from regimeradar.models.hmm_regime import HMM_FEATURE_COLS, STATE_NAMES, OnlineHMMRegimeFilter
from regimeradar.models.lgbm_quantile import LGBM_FEATURE_COLS, LGBMQuantileForecaster


def train_hmm_from_parquet(data_dir: Path, out_path: Path) -> OnlineHMMRegimeFilter:
    """Load recorded Parquet data, fit a 3-state GaussianHMM, and save with joblib."""
    df = build_features_from_parquet(data_dir)
    if len(df) < 30:
        raise RuntimeError(f"Need at least 30 1Hz rows to train HMM, found {len(df)} in {data_dir}")

    df = df.iloc[10:].reset_index(drop=True) if len(df) > 40 else df
    x_raw = np.nan_to_num(df[HMM_FEATURE_COLS].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_raw)

    hmm = GaussianHMM(
        n_components=3,
        covariance_type="diag",
        n_iter=200,
        min_covar=1e-2,
        random_state=42,
    )
    hmm.fit(x_scaled)

    order = np.argsort(hmm.means_[:, 0])
    startprob = hmm.startprob_[order]
    transmat = hmm.transmat_[np.ix_(order, order)]
    means = hmm.means_[order]
    covars = hmm.covars_[order]

    trained_hours = len(df) / 3600.0
    filt = OnlineHMMRegimeFilter(
        startprob=startprob,
        transmat=transmat,
        means=means,
        covars=covars,
        scaler=scaler,
        feature_cols=HMM_FEATURE_COLS,
        state_names=STATE_NAMES,
        trained_hours=trained_hours,
    )
    filt.save(out_path)
    return filt


def train_lgbm_from_parquet(
    data_dir: Path,
    hmm_path: Path,
    out_path: Path,
) -> tuple[LGBMQuantileForecaster, dict[str, float]]:
    """Train LightGBM quantile models (q10/q50/q90) with 3s subsampling and 60s embargo."""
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
    sub = df.iloc[::3].reset_index(drop=True)
    if len(sub) < 30:
        raise RuntimeError(f"Need at least 30 subsampled rows (found {len(sub)}). Keep recording!")

    split_idx = int(len(sub) * 0.70)
    split_sec = int(sub.loc[split_idx, "sec"])
    train_df = sub[sub["sec"] <= split_sec].reset_index(drop=True)
    val_df = sub[sub["sec"] >= split_sec + 60].reset_index(drop=True)
    if len(val_df) < 5:
        train_df = sub[sub["sec"] <= int(sub["sec"].max()) - 65].reset_index(drop=True)
        val_df = sub[sub["sec"] >= int(train_df["sec"].max()) + 60].reset_index(drop=True)

    x_train = np.nan_to_num(
        train_df[LGBM_FEATURE_COLS].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0
    )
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
        reg.fit(x_train, y_train)
        models[alpha] = reg

    trained_hours = len(df) / 3600.0
    forecaster = LGBMQuantileForecaster(
        models=models,
        feature_cols=LGBM_FEATURE_COLS,
        trained_hours=trained_hours,
    )
    forecaster.save(out_path)

    metrics: dict[str, float] = {"n_val": float(len(val_df)), "trained_hours": trained_hours}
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

        metrics["lgbm_pinball"] = float(np.mean(lgbm_losses))
        metrics["ewma_pinball"] = float(np.mean(ewma_losses))
        metrics["coverage_80"] = float(np.mean(covered))

    return forecaster, metrics


def backup_and_retrain(
    data_dir: Path = Path("data/raw"),
    artifacts_dir: Path = Path("artifacts"),
) -> tuple[OnlineHMMRegimeFilter, LGBMQuantileForecaster, dict[str, float]]:
    """Backup existing artifacts (.bak) and retrain HMM + LightGBM."""
    hmm_out = artifacts_dir / "hmm_regime.joblib"
    lgbm_out = artifacts_dir / "lgbm_quantile.joblib"
    for p in (hmm_out, lgbm_out):
        if p.exists():
            shutil.copy2(p, p.with_suffix(p.suffix + ".bak"))

    filt = train_hmm_from_parquet(data_dir, hmm_out)
    forecaster, metrics = train_lgbm_from_parquet(data_dir, hmm_out, lgbm_out)
    return filt, forecaster, metrics
