"""Tests proving strict causality of features, baselines, and 30s labeling."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

from regimeradar.engine.labeler import ForecastLabeler
from regimeradar.engine.pipeline import FeaturePipeline
from regimeradar.models.baselines import EwmaForecaster, PersistenceForecaster, pinball_loss


def _synthetic_events(n_seconds: int = 80, spike_after: int | None = None) -> list[dict]:
    events: list[dict] = []
    price = 90_000.0
    for s in range(n_seconds):
        step = 1.0 if (spike_after is None or s < spike_after) else 25.0
        price += step * (1.0 if s % 2 == 0 else -0.8)
        events.append(
            {
                "type": "book",
                "recv_ts": float(1_700_000_000 + s) + 0.1,
                "last_update_id": s,
                "bids": [(price - 0.5, 2.0), (price - 1.5, 3.0)],
                "asks": [(price + 0.5, 1.5), (price + 1.5, 2.5)],
            }
        )
        events.append(
            {
                "type": "trade",
                "recv_ts": float(1_700_000_000 + s) + 0.2,
                "trade_ts": float(1_700_000_000 + s) + 0.15,
                "agg_id": s,
                "price": price,
                "qty": 0.5 if (spike_after is None or s < spike_after) else 5.0,
                "is_buyer_maker": (s % 2 == 1),
            }
        )
    return events


def test_features_are_strictly_causal() -> None:
    """Modifying events after time T must not alter any feature row emitted at or before T."""
    prefix_events = _synthetic_events(n_seconds=60, spike_after=None)
    mutated_events = _synthetic_events(n_seconds=80, spike_after=45)

    p1 = FeaturePipeline()
    rows1: list[dict] = []
    for ev in prefix_events:
        if ev["recv_ts"] < 1_700_000_045.0:
            rows1.extend(p1.on_event(ev))

    p2 = FeaturePipeline()
    rows2: list[dict] = []
    for ev in mutated_events:
        rows2.extend(p2.on_event(ev))

    cutoff = 1_700_000_044
    r1_before = [r for r in rows1 if r["sec"] <= cutoff]
    r2_before = [r for r in rows2 if r["sec"] <= cutoff]

    assert len(r1_before) == len(r2_before) > 20
    for a, b in zip(r1_before, r2_before):
        assert a["sec"] == b["sec"]
        for key in ("mid", "spread_bps", "imbalance_5", "trade_count_30s", "rv_30s", "ewma_vol"):
            assert math.isclose(a[key], b[key], rel_tol=1e-12, abs_tol=1e-12)


def test_pinball_loss_properties() -> None:
    assert pinball_loss(-8.0, -8.0, 0.5) == 0.0
    assert math.isclose(pinball_loss(-7.0, -8.0, 0.9), 0.9, rel_tol=1e-12)
    assert math.isclose(pinball_loss(-9.0, -8.0, 0.9), 0.1, rel_tol=1e-12)


def test_labeler_resolves_after_30_seconds(tmp_path: Path) -> None:
    async def run() -> None:
        labeler = ForecastLabeler(db_path=tmp_path / "test.db")
        await labeler.init_db()
        p_model = PersistenceForecaster()
        e_model = EwmaForecaster()

        pipe = FeaturePipeline()
        rows: list[dict] = []
        for ev in _synthetic_events(n_seconds=70):
            rows.extend(pipe.on_event(ev))

        resolved_total = 0
        for row in rows:
            preds = {
                "persistence": p_model.predict(row),
                "ewma": e_model.predict(row),
            }
            resolved = await labeler.record_and_resolve(
                sec=row["sec"],
                mid=row["mid"],
                rv30_now=row["rv_30s"],
                preds=preds,
            )
            for res in resolved:
                p_model.update(res["actual_log_rv30"], res["preds"]["persistence"]["q50"])
                e_model.update(res["actual_log_rv30"], res["preds"]["ewma"]["q50"])
            resolved_total += len(resolved)

        board = labeler.get_scoreboard()
        await labeler.close()
        assert resolved_total > 15
        assert board["n_resolved"] == resolved_total
        assert "persistence" in board["models"]
        assert "ewma" in board["models"]

    asyncio.run(run())
