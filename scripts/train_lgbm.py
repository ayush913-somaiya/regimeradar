"""Train LightGBM quantile models (q10, q50, q90) on log(RV30) with causal split & embargo."""

from __future__ import annotations

import argparse
from pathlib import Path

from regimeradar.models.training import train_lgbm_from_parquet


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LightGBM quantile models on recorded Parquet.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--hmm-path", type=Path, default=Path("artifacts/hmm_regime.joblib"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/lgbm_quantile.joblib"))
    args = parser.parse_args()
    forecaster, metrics = train_lgbm_from_parquet(args.data_dir, args.hmm_path, args.out)
    if metrics["n_val"] > 0:
        print(
            f"Validation (n={int(metrics['n_val'])}, 60s embargo): "
            f"LGBM pinball={metrics['lgbm_pinball']:.4f}, "
            f"EWMA pinball={metrics['ewma_pinball']:.4f}, "
            f"80% coverage={metrics['coverage_80']*100:.1f}%"
        )
    print(f"Saved LightGBM quantile model to {args.out} (trained_hours={forecaster.trained_hours:.3f})")


if __name__ == "__main__":
    main()
