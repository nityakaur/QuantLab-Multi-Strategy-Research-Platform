"""Export structured research outputs and a concise Markdown summary."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def export_research_outputs(
    output_directory: str | Path,
    prices: pd.DataFrame,
    strategy_returns: pd.DataFrame,
    equity_curves: pd.DataFrame,
    metrics: pd.DataFrame,
    stress_results: pd.DataFrame,
    weights: dict[str, pd.DataFrame],
) -> Path:
    path = Path(output_directory)
    path.mkdir(parents=True, exist_ok=True)

    prices.to_csv(path / "clean_prices.csv")
    strategy_returns.to_csv(path / "strategy_returns.csv")
    equity_curves.to_csv(path / "equity_curves.csv")
    metrics.to_csv(path / "performance_metrics.csv")
    stress_results.to_csv(path / "stress_test_results.csv")

    weights_path = path / "weights"
    weights_path.mkdir(exist_ok=True)
    for strategy, frame in weights.items():
        safe_name = strategy.lower().replace(" ", "_").replace("-", "_")
        frame.to_csv(weights_path / f"{safe_name}_weights.csv")

    best_sharpe = metrics["Sharpe Ratio"].replace([float("inf"), float("-inf")], pd.NA).dropna()
    leader = best_sharpe.idxmax() if not best_sharpe.empty else "Not available"
    summary = f"""# QuantLab Research Summary

## Research scope
The platform compared multiple systematic strategies under a shared, lagged and transaction-cost-aware backtesting framework.

## Strategies
{chr(10).join(f'- {name}' for name in strategy_returns.columns)}

## Highest in-sample Sharpe ratio
**{leader}**

## Important limitations
- Historical results are not a forecast of future performance.
- Yahoo Finance data are suitable for educational research, not institutional execution.
- The sample universe may contain survivorship and selection bias.
- The backtest uses simplified end-of-period execution, cost and liquidity assumptions.
- Taxes, borrow constraints and live operational failures are not modelled.
"""
    (path / "research_summary.md").write_text(summary, encoding="utf-8")
    return path
