"""Offline tests using deterministic synthetic market data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantlab.backtest import BacktestEngine
from quantlab.metrics import performance_metrics
from quantlab.strategies import (
    MeanReversionStrategy,
    MomentumStrategy,
    VolatilityAdjustedTrendStrategy,
)


def synthetic_prices(rows: int = 800, assets: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2018-01-01", periods=rows)
    shocks = rng.normal(0.0003, 0.01, size=(rows, assets))
    values = 100.0 * np.exp(np.cumsum(shocks, axis=0))
    return pd.DataFrame(values, index=dates, columns=[f"A{i}" for i in range(assets)])


def test_strategy_weights_are_valid() -> None:
    prices = synthetic_prices()
    strategies = [
        MomentumStrategy(),
        MeanReversionStrategy(),
        VolatilityAdjustedTrendStrategy(),
    ]
    for strategy in strategies:
        weights = strategy.generate_weights(prices)
        assert weights.shape == prices.shape
        assert (weights >= -1e-12).all().all()
        assert (weights.sum(axis=1) <= 1.000001).all()


def test_backtest_lags_execution() -> None:
    prices = synthetic_prices(rows=300, assets=2)
    target = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    target.iloc[10:, 0] = 1.0
    result = BacktestEngine(execution_lag=1).run("Test", prices, target)
    assert result.executed_weights.iloc[10, 0] == 0.0
    assert result.executed_weights.iloc[11, 0] == 1.0


def test_metrics_are_computable() -> None:
    prices = synthetic_prices(rows=400, assets=2)
    target = pd.DataFrame(0.5, index=prices.index, columns=prices.columns)
    result = BacktestEngine().run("Test", prices, target)
    metrics = performance_metrics(result.net_returns, trading_fraction=result.trading_fraction)
    assert "Sharpe Ratio" in metrics.index
    assert np.isfinite(metrics["Total Return"])
