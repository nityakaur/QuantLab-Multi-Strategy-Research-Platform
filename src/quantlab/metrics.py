"""Institutional-style performance and risk metrics."""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import pandas as pd

from .features import drawdown_from_returns


def _safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator and np.isfinite(denominator) else np.nan


def performance_metrics(
    returns: pd.Series,
    benchmark_returns: pd.Series | None = None,
    annual_risk_free_rate: float = 0.03,
    periods_per_year: int = 252,
    trading_fraction: pd.Series | None = None,
) -> pd.Series:
    clean = returns.dropna().astype(float)
    if clean.empty:
        raise ValueError("Cannot calculate metrics for an empty return series.")

    years = len(clean) / periods_per_year
    terminal_wealth = float((1.0 + clean).prod())
    total_return = terminal_wealth - 1.0
    cagr = terminal_wealth ** (1.0 / years) - 1.0 if years > 0 and terminal_wealth > 0 else np.nan
    annual_vol = float(clean.std(ddof=1) * math.sqrt(periods_per_year))

    daily_rf = (1.0 + annual_risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    excess = clean - daily_rf
    sharpe = _safe_divide(float(excess.mean() * periods_per_year), annual_vol)

    downside = np.minimum(excess.to_numpy(), 0.0)
    downside_deviation = float(np.sqrt(np.mean(np.square(downside))) * math.sqrt(periods_per_year))
    sortino = _safe_divide(float(excess.mean() * periods_per_year), downside_deviation)

    drawdown = drawdown_from_returns(clean)
    max_drawdown = float(drawdown.min())
    calmar = _safe_divide(cagr, abs(max_drawdown))

    quantile = float(clean.quantile(0.05))
    var_95 = max(0.0, -quantile)
    tail = clean[clean <= quantile]
    expected_shortfall_95 = max(0.0, -float(tail.mean())) if not tail.empty else np.nan

    beta = np.nan
    alpha = np.nan
    information_ratio = np.nan
    if benchmark_returns is not None:
        aligned = pd.concat([clean.rename("strategy"), benchmark_returns.rename("benchmark")], axis=1).dropna()
        if len(aligned) > 2 and aligned["benchmark"].var(ddof=1) > 0:
            beta = float(aligned.cov().loc["strategy", "benchmark"] / aligned["benchmark"].var(ddof=1))
            alpha = float(
                (aligned["strategy"].mean() - daily_rf)
                - beta * (aligned["benchmark"].mean() - daily_rf)
            ) * periods_per_year
            active = aligned["strategy"] - aligned["benchmark"]
            tracking_error = float(active.std(ddof=1) * math.sqrt(periods_per_year))
            information_ratio = _safe_divide(float(active.mean() * periods_per_year), tracking_error)

    annual_turnover = np.nan
    if trading_fraction is not None:
        annual_turnover = float(trading_fraction.reindex(clean.index).fillna(0.0).mean() * periods_per_year)

    return pd.Series(
        {
            "Total Return": total_return,
            "CAGR": cagr,
            "Annualized Volatility": annual_vol,
            "Sharpe Ratio": sharpe,
            "Sortino Ratio": sortino,
            "Maximum Drawdown": max_drawdown,
            "Calmar Ratio": calmar,
            "Historical VaR 95%": var_95,
            "Expected Shortfall 95%": expected_shortfall_95,
            "Beta": beta,
            "Annualized Alpha": alpha,
            "Information Ratio": information_ratio,
            "Positive Day Rate": float((clean > 0).mean()),
            "Best Day": float(clean.max()),
            "Worst Day": float(clean.min()),
            "Annualized Turnover": annual_turnover,
        },
        name=returns.name,
    )


def metrics_table(
    strategy_returns: Mapping[str, pd.Series],
    benchmark_returns: pd.Series,
    annual_risk_free_rate: float = 0.03,
    periods_per_year: int = 252,
    trading_fractions: Mapping[str, pd.Series] | None = None,
) -> pd.DataFrame:
    rows = {}
    for name, returns in strategy_returns.items():
        turnover = trading_fractions.get(name) if trading_fractions else None
        rows[name] = performance_metrics(
            returns,
            benchmark_returns=benchmark_returns,
            annual_risk_free_rate=annual_risk_free_rate,
            periods_per_year=periods_per_year,
            trading_fraction=turnover,
        )
    return pd.DataFrame(rows).T


def rolling_sharpe(
    returns: pd.DataFrame,
    window: int = 126,
    annual_risk_free_rate: float = 0.03,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    daily_rf = (1.0 + annual_risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    excess = returns - daily_rf
    mean = excess.rolling(window, min_periods=window).mean() * periods_per_year
    vol = returns.rolling(window, min_periods=window).std(ddof=1) * np.sqrt(periods_per_year)
    return mean / vol.replace(0.0, np.nan)
