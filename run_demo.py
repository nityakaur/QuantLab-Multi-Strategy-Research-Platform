"""Run the complete QuantLab research pipeline outside Colab."""

from __future__ import annotations

import pandas as pd

from quantlab import (
    BacktestEngine,
    MarketDataLoader,
    MeanReversionStrategy,
    MomentumStrategy,
    ResearchConfig,
    VolatilityAdjustedTrendStrategy,
    export_research_outputs,
    metrics_table,
    stress_test,
)


def main() -> None:
    config = ResearchConfig()
    loader = MarketDataLoader(min_history=config.min_history)
    prices, quality = loader.download_prices(
        config.tickers,
        config.start_date,
        config.end_date,
        config.interval,
    )
    print("Data quality:", quality)

    strategies = [
        MomentumStrategy(),
        MeanReversionStrategy(),
        VolatilityAdjustedTrendStrategy(),
    ]
    engine = BacktestEngine(
        initial_capital=config.initial_capital,
        trading_cost_rate=config.trading_cost_rate,
        execution_lag=config.execution_lag,
    )

    results = {}
    for strategy in strategies:
        target_weights = strategy.generate_weights(prices)
        results[strategy.name] = engine.run(strategy.name, prices, target_weights)
    results["Equal Weight"] = engine.equal_weight_benchmark(prices)

    returns = pd.DataFrame({name: result.net_returns for name, result in results.items()})
    equity = pd.DataFrame({name: result.equity_curve for name, result in results.items()})
    turnovers = {name: result.trading_fraction for name, result in results.items()}

    metrics = metrics_table(
        strategy_returns={name: returns[name] for name in returns.columns},
        benchmark_returns=returns["Equal Weight"],
        annual_risk_free_rate=config.annual_risk_free_rate,
        periods_per_year=config.periods_per_year,
        trading_fractions=turnovers,
    )
    stress = stress_test(returns, periods_per_year=config.periods_per_year)

    output_path = export_research_outputs(
        "outputs",
        prices=prices,
        strategy_returns=returns,
        equity_curves=equity,
        metrics=metrics,
        stress_results=stress,
        weights={name: result.executed_weights for name, result in results.items()},
    )
    print(metrics.round(4))
    print(f"Outputs written to {output_path.resolve()}")


if __name__ == "__main__":
    main()
