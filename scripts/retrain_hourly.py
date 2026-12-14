"""Hourly retraining helper for HMM and LightGBM with .bak rollback backup."""

from __future__ import annotations

import shutil
from pathlib import Path

from scripts.train_hmm import train_hmm
from scripts.train_lgbm import train_lgbm


def backup_file(path: Path) -> None:
    if path.exists():
        shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))


def main() -> None:
    data_dir = Path("data/raw")
    hmm_out = Path("artifacts/hmm_regime.joblib")
    lgbm_out = Path("artifacts/lgbm_quantile.joblib")

    backup_file(hmm_out)
    backup_file(lgbm_out)

    train_hmm(data_dir, hmm_out)
    train_lgbm(data_dir, hmm_out, lgbm_out)


if __name__ == "__main__":
    main()
