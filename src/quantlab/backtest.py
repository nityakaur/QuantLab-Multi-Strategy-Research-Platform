"""A vectorized, cost-aware, lagged multi-asset backtesting engine."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .features import simple_returns


@dataclass
class BacktestResult:
    name: str
    target_weights: pd.DataFrame
    executed_weights: pd.DataFrame
    asset_returns: pd.DataFrame
    gross_returns: pd.Series
    net_returns: pd.Series
    trading_fraction: pd.Series
    trading_costs: pd.Series
    equity_curve: pd.Series


class BacktestEngine:
    """Apply target weights with an execution lag and explicit trading costs."""

    def __init__(
        self,
        initial_capital: float = 100_000.0,
        trading_cost_rate: float = 0.0007,
        execution_lag: int = 1,
    ) -> None:
        if initial_capital <= 0:
            raise ValueError("initial_capital must be positive.")
        if trading_cost_rate < 0:
            raise ValueError("trading_cost_rate cannot be negative.")
        if execution_lag < 1:
            raise ValueError("execution_lag must be at least one period.")
        self.initial_capital = initial_capital
        self.trading_cost_rate = trading_cost_rate
        self.execution_lag = execution_lag

    def run(self, name: str, prices: pd.DataFrame, target_weights: pd.DataFrame) -> BacktestResult:
        if prices.empty or target_weights.empty:
            raise ValueError("Prices and target_weights must be non-empty.")

        common_columns = prices.columns.intersection(target_weights.columns)
        if len(common_columns) == 0:
            raise ValueError("Prices and weights do not share any asset columns.")

        prices = prices.loc[:, common_columns].copy()
        weights = target_weights.reindex(index=prices.index, columns=common_columns).fillna(0.0)
        if (weights < -1e-12).any().any():
            raise ValueError("This engine configuration expects long-only weights.")
        if (weights.sum(axis=1) > 1.000001).any():
            raise ValueError("Target weights exceed 100% gross exposure.")

        asset_returns = simple_returns(prices).fillna(0.0)
        executed = weights.shift(self.execution_lag).fillna(0.0)
        gross = (executed * asset_returns).sum(axis=1).rename(name)

        trades = executed.diff().abs()
        trades.iloc[0] = executed.iloc[0].abs()
        trading_fraction = trades.sum(axis=1).rename(f"{name} Trading Fraction")
        costs = (trading_fraction * self.trading_cost_rate).rename(f"{name} Trading Costs")
        net = (gross - costs).rename(name)
        equity = ((1.0 + net).cumprod() * self.initial_capital).rename(name)

        return BacktestResult(
            name=name,
            target_weights=weights,
            executed_weights=executed,
            asset_returns=asset_returns,
            gross_returns=gross,
            net_returns=net,
            trading_fraction=trading_fraction,
            trading_costs=costs,
            equity_curve=equity,
        )

    def equal_weight_benchmark(self, prices: pd.DataFrame, name: str = "Equal Weight") -> BacktestResult:
        weights = pd.DataFrame(1.0 / prices.shape[1], index=prices.index, columns=prices.columns)
        return self.run(name, prices, weights)
