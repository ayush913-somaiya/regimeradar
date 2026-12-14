"""Hourly retraining helper for HMM and LightGBM with .bak rollback backup."""

from __future__ import annotations

from pathlib import Path

from regimeradar.models.training import backup_and_retrain


def main() -> None:
    filt, forecaster, metrics = backup_and_retrain(
        data_dir=Path("data/raw"),
        artifacts_dir=Path("artifacts"),
    )
    print(
        f"Retrained HMM ({filt.trained_hours:.3f}h) and LightGBM ({forecaster.trained_hours:.3f}h); "
        f"val n={int(metrics.get('n_val', 0))}"
    )


if __name__ == "__main__":
    main()
