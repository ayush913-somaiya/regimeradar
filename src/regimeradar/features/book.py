"""Order-book microstructure features computed from top-20 depth snapshots."""

from __future__ import annotations

from collections.abc import Sequence

Level = tuple[float, float]


def compute_imbalance(bids: Sequence[Level], asks: Sequence[Level], k: int) -> float:
    """Volume imbalance (bid - ask) / (bid + ask) across the top-k levels."""
    bid_vol = sum(q for _, q in bids[:k])
    ask_vol = sum(q for _, q in asks[:k])
    total = bid_vol + ask_vol
    if total <= 0.0:
        return 0.0
    return (bid_vol - ask_vol) / total


def compute_depth_usd(
    levels: Sequence[Level],
    mid: float,
    bps: float,
    *,
    is_bid: bool,
) -> float:
    """Total quoted notional (USD) within `bps` basis points of `mid`."""
    if mid <= 0.0:
        return 0.0
    factor = bps / 10_000.0
    if is_bid:
        cutoff = mid * (1.0 - factor)
        return sum(p * q for p, q in levels if p >= cutoff)
    cutoff = mid * (1.0 + factor)
    return sum(p * q for p, q in levels if p <= cutoff)


def compute_book_features(
    bids: Sequence[Level],
    asks: Sequence[Level],
    prev_depth_25bps: float | None = None,
) -> dict[str, float]:
    """Compute causal order-book features from a single top-20 snapshot."""
    if not bids or not asks:
        return {
            "mid": 0.0,
            "best_bid": 0.0,
            "best_ask": 0.0,
            "spread_bps": 0.0,
            "imbalance_5": 0.0,
            "imbalance_10": 0.0,
            "imbalance_20": 0.0,
            "abs_imbalance_10": 0.0,
            "depth_bid_5bps": 0.0,
            "depth_ask_5bps": 0.0,
            "depth_bid_10bps": 0.0,
            "depth_ask_10bps": 0.0,
            "depth_bid_25bps": 0.0,
            "depth_ask_25bps": 0.0,
            "depth_total_25bps": 0.0,
            "depth_thinning_rate": 0.0,
            "microprice_offset_bps": 0.0,
        }

    best_bid, bid_q0 = bids[0]
    best_ask, ask_q0 = asks[0]
    mid = 0.5 * (best_bid + best_ask)
    spread_bps = ((best_ask - best_bid) / mid) * 10_000.0 if mid > 0.0 else 0.0

    imb5 = compute_imbalance(bids, asks, 5)
    imb10 = compute_imbalance(bids, asks, 10)
    imb20 = compute_imbalance(bids, asks, 20)

    db5 = compute_depth_usd(bids, mid, 5.0, is_bid=True)
    da5 = compute_depth_usd(asks, mid, 5.0, is_bid=False)
    db10 = compute_depth_usd(bids, mid, 10.0, is_bid=True)
    da10 = compute_depth_usd(asks, mid, 10.0, is_bid=False)
    db25 = compute_depth_usd(bids, mid, 25.0, is_bid=True)
    da25 = compute_depth_usd(asks, mid, 25.0, is_bid=False)
    depth_total_25 = db25 + da25

    if prev_depth_25bps is not None and prev_depth_25bps > 0.0:
        thinning = (prev_depth_25bps - depth_total_25) / max(prev_depth_25bps, 1.0)
        thinning = max(min(thinning, 1.0), -1.0)
    else:
        thinning = 0.0

    top_qty = bid_q0 + ask_q0
    if top_qty > 0.0 and mid > 0.0:
        microprice = (best_ask * bid_q0 + best_bid * ask_q0) / top_qty
        micro_offset_bps = ((microprice - mid) / mid) * 10_000.0
    else:
        micro_offset_bps = 0.0

    return {
        "mid": mid,
        "best_bid": best_bid,
        "best_ask": best_ask,
        "spread_bps": spread_bps,
        "imbalance_5": imb5,
        "imbalance_10": imb10,
        "imbalance_20": imb20,
        "abs_imbalance_10": abs(imb10),
        "depth_bid_5bps": db5,
        "depth_ask_5bps": da5,
        "depth_bid_10bps": db10,
        "depth_ask_10bps": da10,
        "depth_bid_25bps": db25,
        "depth_ask_25bps": da25,
        "depth_total_25bps": depth_total_25,
        "depth_thinning_rate": thinning,
        "microprice_offset_bps": micro_offset_bps,
    }
