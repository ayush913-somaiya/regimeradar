"""Train a 3-state GaussianHMM (Calm / Active / Flash) on recorded Parquet features."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

from regimeradar.engine.pipeline import build_features_from_parquet
from regimeradar.models.hmm_regime import HMM_FEATURE_COLS, STATE_NAMES, OnlineHMMRegimeFilter


def train_hmm(data_dir: Path, out_path: Path) -> OnlineHMMRegimeFilter:
    df = build_features_from_parquet(data_dir)
    if len(df) < 30:
        raise RuntimeError(f"Need at least 30 1Hz rows to train HMM, found {len(df)} in {data_dir}")

    # Skip initial warm-up seconds before rv_10s settles
    df = df.iloc[10:].reset_index(drop=True) if len(df) > 40 else df
    X_raw = np.nan_to_num(df[HMM_FEATURE_COLS].to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    hmm = GaussianHMM(
        n_components=3,
        covariance_type="diag",
        n_iter=200,
        min_covar=1e-2,
        random_state=42,
    )
    hmm.fit(X_scaled)

    # Order states by mean log_rv_10s (column 0): Calm < Active < Flash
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
    print(f"Saved HMM to {out_path} (rows={len(df)}, trained_hours={trained_hours:.3f})")
    for i, name in enumerate(STATE_NAMES):
        print(f"  State {name}: scaled mean log_rv_10s={means[i, 0]:.3f}, startprob={startprob[i]:.3f}")
    return filt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 3-state GaussianHMM on recorded Parquet.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/hmm_regime.joblib"))
    args = parser.parse_args()
    train_hmm(args.data_dir, args.out)


if __name__ == "__main__":
    main()
