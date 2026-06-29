"""Vectorized quantitative feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple percentage returns with invalid values removed."""
    return prices.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Continuously compounded returns."""
    return np.log(prices / prices.shift(1)).replace([np.inf, -np.inf], np.nan)


def momentum(prices: pd.DataFrame, lookback: int = 126, skip: int = 21) -> pd.DataFrame:
    """Cross-sectional momentum using a skip period to reduce short-term reversal contamination."""
    if lookback <= skip or skip < 0:
        raise ValueError("lookback must be greater than skip, and skip cannot be negative.")
    return prices.shift(skip).pct_change(lookback - skip, fill_method=None)


def rolling_zscore(prices: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Price deviation from its rolling mean in rolling-standard-deviation units."""
    if window < 2:
        raise ValueError("window must be at least 2.")
    mean = prices.rolling(window, min_periods=window).mean()
    std = prices.rolling(window, min_periods=window).std(ddof=1).replace(0.0, np.nan)
    return (prices - mean) / std


def annualized_volatility(
    prices: pd.DataFrame,
    window: int = 63,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Rolling annualized standard deviation of simple returns."""
    if window < 2:
        raise ValueError("window must be at least 2.")
    return simple_returns(prices).rolling(window, min_periods=window).std(ddof=1) * np.sqrt(
        periods_per_year
    )


def moving_average(prices: pd.DataFrame, window: int) -> pd.DataFrame:
    if window < 1:
        raise ValueError("window must be positive.")
    return prices.rolling(window, min_periods=window).mean()


def drawdown_from_returns(returns: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    wealth = (1.0 + returns.fillna(0.0)).cumprod()
    return wealth / wealth.cummax() - 1.0
