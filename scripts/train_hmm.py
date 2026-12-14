"""Train a 3-state GaussianHMM (Calm / Active / Flash) on recorded Parquet features."""

from __future__ import annotations

import argparse
from pathlib import Path

from regimeradar.models.hmm_regime import STATE_NAMES
from regimeradar.models.training import train_hmm_from_parquet


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 3-state GaussianHMM on recorded Parquet.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/hmm_regime.joblib"))
    args = parser.parse_args()
    filt = train_hmm_from_parquet(args.data_dir, args.out)
    print(f"Saved HMM to {args.out} (trained_hours={filt.trained_hours:.3f})")
    for i, name in enumerate(STATE_NAMES):
        print(
            f"  State {name}: scaled mean log_rv_10s={filt.means[i, 0]:.3f}, "
            f"startprob={filt.startprob[i]:.3f}"
        )


if __name__ == "__main__":
    main()
