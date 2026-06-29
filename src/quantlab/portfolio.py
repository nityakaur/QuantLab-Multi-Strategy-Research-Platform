"""Portfolio construction and rebalancing utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd


def normalize_long_only(raw_weights: pd.DataFrame) -> pd.DataFrame:
    """Convert non-negative scores into fully invested long-only weights."""
    weights = raw_weights.clip(lower=0.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    totals = weights.sum(axis=1).replace(0.0, np.nan)
    return weights.div(totals, axis=0).fillna(0.0)


def cap_long_only_weights(weights: pd.DataFrame, max_weight: float = 0.40) -> pd.DataFrame:
    """Iteratively enforce a maximum long-only position while retaining cash if infeasible."""
    if not 0 < max_weight <= 1:
        raise ValueError("max_weight must be in (0, 1].")

    capped = normalize_long_only(weights)
    values = capped.to_numpy(copy=True)

    for row_idx in range(values.shape[0]):
        row = values[row_idx]
        active = row > 0
        if not active.any():
            continue

        # Reallocate excess to uncapped active positions. If too few positions exist,
        # residual capital remains as implicit cash rather than violating the cap.
        for _ in range(values.shape[1] + 2):
            over = row > max_weight + 1e-12
            if not over.any():
                break
            excess = float((row[over] - max_weight).sum())
            row[over] = max_weight
            receivers = active & ~over & (row < max_weight - 1e-12)
            if not receivers.any() or excess <= 0:
                break
            receiver_total = row[receivers].sum()
            if receiver_total > 0:
                row[receivers] += excess * row[receivers] / receiver_total
            else:
                row[receivers] += excess / receivers.sum()

        row[:] = np.clip(row, 0.0, max_weight)
        values[row_idx] = row

    return pd.DataFrame(values, index=capped.index, columns=capped.columns)


def rebalance_weights(weights: pd.DataFrame, frequency: str = "M") -> pd.DataFrame:
    """Keep target weights only on rebalance dates, then hold them between rebalances."""
    if weights.empty:
        return weights.copy()

    frequency = frequency.upper()
    period_aliases = {"D": "D", "W": "W", "M": "M", "Q": "Q", "Y": "Y"}
    if frequency not in period_aliases:
        raise ValueError(f"Unsupported rebalance frequency: {frequency}")

    periods = pd.Series(weights.index.to_period(period_aliases[frequency]), index=weights.index)
    rebalance_dates = periods.ne(periods.shift(1))
    held = weights.where(rebalance_dates, np.nan).ffill().fillna(0.0)
    return held
