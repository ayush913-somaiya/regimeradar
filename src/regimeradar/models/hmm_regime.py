"""Causal online forward-filtered Hidden Markov Model regime detector."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
from scipy.special import logsumexp

HMM_FEATURE_COLS = [
    "log_rv_10s",
    "spread_bps",
    "abs_imbalance_10",
    "log_trade_intensity",
    "depth_thinning_rate",
]
STATE_NAMES = ["Calm", "Active", "Flash"]


class OnlineHMMRegimeFilter:
    """Strictly causal forward filter (alpha_t ∝ (alpha_{t-1} @ A) * emission_t)."""

    def __init__(
        self,
        startprob: np.ndarray,
        transmat: np.ndarray,
        means: np.ndarray,
        covars: np.ndarray,
        scaler: Any,
        feature_cols: list[str] | None = None,
        state_names: list[str] | None = None,
        trained_hours: float = 0.0,
    ) -> None:
        self.startprob = np.asarray(startprob, dtype=float)
        self.transmat = np.asarray(transmat, dtype=float)
        self.means = np.asarray(means, dtype=float)
        self.covars = np.asarray(covars, dtype=float)
        self.scaler = scaler
        self.feature_cols = feature_cols or list(HMM_FEATURE_COLS)
        self.state_names = state_names or list(STATE_NAMES)
        self.trained_hours = float(trained_hours)

        self._n_states = len(self.state_names)
        self._log_startprob = np.log(np.clip(self.startprob, 1e-12, 1.0))
        self._log_transmat = np.log(np.clip(self.transmat, 1e-12, 1.0))
        self._alpha: np.ndarray | None = None

    def reset(self) -> None:
        self._alpha = None

    def _log_emission(self, x_scaled: np.ndarray) -> np.ndarray:
        """Compute diagonal Gaussian log-likelihood log p(x_t | state=k) for each state k."""
        n_dim = x_scaled.shape[0]
        covs = self.covars
        # Support hmmlearn diag covars shape (K, D) or (K, D, D)
        if covs.ndim == 3:
            diag_vars = np.diagonal(covs, axis1=1, axis2=2)
        else:
            diag_vars = covs
        diag_vars = np.clip(diag_vars, 1e-6, None)
        diff = x_scaled[None, :] - self.means
        log_det = np.sum(np.log(2.0 * math.pi * diag_vars), axis=1)
        quad = np.sum((diff * diff) / diag_vars, axis=1)
        return -0.5 * (log_det + quad)

    def step(self, features: Mapping[str, float]) -> dict[str, Any]:
        """Advance the forward filter by 1 observation without lookahead."""
        raw = np.array([[float(features.get(col, 0.0)) for col in self.feature_cols]], dtype=float)
        raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        x_scaled = self.scaler.transform(raw)[0]

        if self._alpha is None:
            log_prior = self._log_startprob
        else:
            log_alpha = np.log(np.clip(self._alpha, 1e-15, 1.0))
            log_prior = logsumexp(log_alpha[:, None] + self._log_transmat, axis=0)

        log_emit = self._log_emission(x_scaled)
        log_post = log_prior + log_emit
        log_post -= logsumexp(log_post)
        alpha = np.exp(log_post)
        alpha /= alpha.sum()
        self._alpha = alpha

        probs = {name: float(alpha[idx]) for idx, name in enumerate(self.state_names)}
        best_idx = int(np.argmax(alpha))
        return {
            "state": self.state_names[best_idx],
            "probs": probs,
            "source": "hmm_forward_filter",
            "trained_hours": self.trained_hours,
        }

    def filter_sequence(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run a fresh causal forward pass over a time-ordered DataFrame."""
        self.reset()
        probs_rows: list[dict[str, float]] = []
        for rec in df[self.feature_cols].to_dict(orient="records"):
            res = self.step(rec)
            p = res["probs"]
            probs_rows.append(
                {
                    "hmm_p_calm": p.get("Calm", 0.34),
                    "hmm_p_active": p.get("Active", 0.33),
                    "hmm_p_flash": p.get("Flash", 0.33),
                }
            )
        return pd.DataFrame(probs_rows, index=df.index)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "startprob": self.startprob,
            "transmat": self.transmat,
            "means": self.means,
            "covars": self.covars,
            "scaler": self.scaler,
            "feature_cols": self.feature_cols,
            "state_names": self.state_names,
            "trained_hours": self.trained_hours,
        }
        joblib.dump(payload, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> OnlineHMMRegimeFilter:
        payload = joblib.load(path)
        return cls(
            startprob=payload["startprob"],
            transmat=payload["transmat"],
            means=payload["means"],
            covars=payload["covars"],
            scaler=payload["scaler"],
            feature_cols=payload.get("feature_cols"),
            state_names=payload.get("state_names"),
            trained_hours=payload.get("trained_hours", 0.0),
        )
