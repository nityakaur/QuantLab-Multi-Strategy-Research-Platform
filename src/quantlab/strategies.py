"""Reusable strategy definitions that output target portfolio weights."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import annualized_volatility, momentum, moving_average, rolling_zscore
from .portfolio import cap_long_only_weights, normalize_long_only, rebalance_weights


@dataclass(frozen=True)
class MomentumStrategy:
    lookback: int = 126
    skip: int = 21
    top_k: int = 3
    rebalance_frequency: str = "M"
    max_weight: float = 0.50
    name: str = "Momentum"

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        if self.top_k < 1:
            raise ValueError("top_k must be positive.")
        scores = momentum(prices, self.lookback, self.skip)
        ranks = scores.rank(axis=1, ascending=False, method="first")
        selected = (ranks <= min(self.top_k, prices.shape[1])) & (scores > 0)
        raw = selected.astype(float)
        weights = cap_long_only_weights(normalize_long_only(raw), self.max_weight)
        return rebalance_weights(weights, self.rebalance_frequency)


@dataclass(frozen=True)
class MeanReversionStrategy:
    window: int = 20
    entry_z: float = 1.75
    exit_z: float = 0.25
    rebalance_frequency: str = "W"
    max_weight: float = 0.40
    name: str = "Mean Reversion"

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        if self.entry_z <= self.exit_z or self.exit_z < 0:
            raise ValueError("Require entry_z > exit_z >= 0.")

        zscores = rolling_zscore(prices, self.window)
        active = pd.DataFrame(False, index=prices.index, columns=prices.columns)

        # Stateful holding logic: enter on a sufficiently negative z-score and exit
        # only after the deviation has substantially normalized.
        for column in prices.columns:
            in_position = False
            states: list[bool] = []
            for z in zscores[column].to_numpy():
                if np.isnan(z):
                    in_position = False
                elif not in_position and z <= -self.entry_z:
                    in_position = True
                elif in_position and z >= -self.exit_z:
                    in_position = False
                states.append(in_position)
            active[column] = states

        weights = cap_long_only_weights(normalize_long_only(active.astype(float)), self.max_weight)
        return rebalance_weights(weights, self.rebalance_frequency)


@dataclass(frozen=True)
class VolatilityAdjustedTrendStrategy:
    fast_window: int = 50
    slow_window: int = 200
    volatility_window: int = 63
    rebalance_frequency: str = "M"
    max_weight: float = 0.40
    name: str = "Vol-Adjusted Trend"

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        if not 1 <= self.fast_window < self.slow_window:
            raise ValueError("Require 1 <= fast_window < slow_window.")

        fast = moving_average(prices, self.fast_window)
        slow = moving_average(prices, self.slow_window)
        trend = (fast > slow).astype(float)
        vol = annualized_volatility(prices, self.volatility_window).replace(0.0, np.nan)
        raw = trend.div(vol)
        weights = cap_long_only_weights(normalize_long_only(raw), self.max_weight)
        return rebalance_weights(weights, self.rebalance_frequency)
