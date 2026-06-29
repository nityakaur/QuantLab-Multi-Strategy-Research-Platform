# QuantLab: Multi-Strategy Quantitative Research Platform

QuantLab is a **Google Colab–ready, cost-aware quantitative research platform** for building, backtesting, comparing and documenting systematic multi-asset investment strategies. It applies one common research standard to momentum, mean-reversion and volatility-adjusted trend models, then evaluates them using portfolio analytics, transaction costs, stress testing and interactive visualisations.

> **Research disclaimer:** This repository is for education and research. It is not investment advice, a broker, an execution system or a promise of future returns.

## 1. Project Overview

The project solves a common research problem: strategies are often evaluated using inconsistent assumptions, making their reported results difficult to compare. QuantLab standardises:

- market-data ingestion and validation;
- feature generation;
- target-weight construction;
- rebalancing and execution lag;
- transaction costs and slippage;
- portfolio performance measurement;
- stress-period analysis;
- interactive research reporting.

The initial platform includes three conceptually different strategies:

1. **Cross-Sectional Momentum** — holds the strongest positive-trend assets.
2. **Mean Reversion** — buys assets after statistically unusual negative deviations and exits as prices normalise.
3. **Volatility-Adjusted Trend** — follows moving-average trends while allocating less risk to more volatile assets.

An equal-weight portfolio is included as a common benchmark.

## 2. Real-World Finance Use Case

A hedge fund, asset manager, bank treasury or proprietary trading team may receive many proposed signals. Before capital is allocated, a research platform must answer:

- Does the signal survive realistic execution delay?
- How much of the gross return disappears after trading costs?
- Is performance driven by one crisis or market regime?
- Is the strategy diversified relative to existing models?
- Does risk remain within drawdown, volatility and exposure limits?
- Are the results reproducible by another researcher?

QuantLab is a smaller educational implementation of that workflow. It does **not** claim to reproduce an institutional execution stack or licensed point-in-time database.

## 3. System Architecture

```text
External Data Sources
        |
        v
+----------------------+        +---------------------+
| MarketDataLoader     |------->| Data Quality Report |
| FredDataLoader       |        +---------------------+
+----------------------+
        |
        v
+----------------------+
| Feature Engineering  |
| returns, momentum,   |
| z-score, volatility, |
| moving averages      |
+----------------------+
        |
        v
+---------------------------------------------------+
| Strategy Layer                                    |
| Momentum | Mean Reversion | Vol-Adjusted Trend   |
+---------------------------------------------------+
        |
        v
+----------------------+      +----------------------+
| Portfolio Layer      |----->| Rebalancing / Caps   |
+----------------------+      +----------------------+
        |
        v
+---------------------------------------------------+
| Cost-Aware Backtest Engine                        |
| execution lag | turnover | slippage | equity curve|
+---------------------------------------------------+
        |
        +-----------------------+
        |                       |
        v                       v
+---------------------+   +--------------------------+
| Risk & Performance  |   | Stress Testing           |
+---------------------+   +--------------------------+
        |                       |
        +-----------+-----------+
                    v
          +----------------------+
          | Plotly Dashboard     |
          | CSV/Markdown Exports |
          +----------------------+
```

## 4. Required APIs and Data Sources

### Implemented in the core platform

- **Yahoo Finance via `yfinance`** — adjusted daily prices for equities, ETFs and other supported instruments.
- **FRED API** — optional official macroeconomic series client for rates, inflation, labour-market or regime features.

### Appropriate institutional upgrades

- **Polygon** — higher-quality intraday trades, quotes and options data.
- **SEC EDGAR** — official filings and XBRL fundamentals for point-in-time factor research.
- **Financial Modeling Prep** — standardised fundamentals, estimates and event calendars.
- **Alpha Vantage** — market, technical, fundamental and macro endpoints.
- **Licensed point-in-time databases** — required for serious historical constituent and delisting controls.

`yfinance` is suitable for educational research, but not a substitute for an exchange-grade, licensed production feed.

## 5. Required Python Libraries

| Library | Purpose |
|---|---|
| `pandas` | Time-series and tabular data handling |
| `numpy` | Vectorised numerical computation |
| `yfinance` | Educational Yahoo Finance data access |
| `requests` | FRED API requests |
| `scipy` | Scientific and optimisation extensions |
| `statsmodels` | Econometric and statistical extensions |
| `scikit-learn` | Future ML and validation modules |
| `plotly` | Interactive professional charts |
| `pytest` | Automated validation |
| `nbformat` / Jupyter | Notebook generation and execution |

## 6. Folder/File Structure

```text
quantlab_project/
├── QuantLab_Multi_Strategy_Research_Platform.ipynb
├── README.md
├── PROJECT_REPORT_TEMPLATE.md
├── requirements.txt
├── pyproject.toml
├── run_demo.py
├── LICENSE
├── .gitignore
├── outputs/
│   └── .gitkeep
├── src/
│   └── quantlab/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── features.py
│       ├── portfolio.py
│       ├── strategies.py
│       ├── backtest.py
│       ├── metrics.py
│       ├── stress.py
│       ├── visuals.py
│       └── report.py
└── tests/
    └── test_quantlab.py
```

Even though the project is runnable in Colab, the modular structure demonstrates software-engineering discipline and makes local development, testing and future deployment easier.

## 7. Step-by-Step Build Guide

### Google Colab

1. Upload the notebook to Colab or open it from GitHub.
2. Run the dependency-installation cell.
3. Edit the configuration cell: tickers, dates, costs and capital.
4. Run the data pipeline and inspect the quality report.
5. Generate strategy weights.
6. Run the shared backtesting engine.
7. Review the performance table and stress tests.
8. Display interactive charts.
9. Export CSV and Markdown deliverables.

### Local execution

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .[dev]
pytest -q
python run_demo.py
```

## 8. Data Collection Pipeline

1. Normalise and de-duplicate ticker symbols.
2. Request adjusted prices through `yfinance`.
3. Handle single-ticker and MultiIndex response formats.
4. Convert timestamps and remove duplicate dates.
5. Convert all values to numeric form.
6. Replace infinite values with missing observations.
7. Forward-fill only short gaps.
8. Remove incomplete rows and unusable assets.
9. Enforce positive prices and minimum sample length.
10. Produce a `DataQualityReport` before modelling.

The optional `FredDataLoader` requests official FRED observations and converts unavailable values into clean numeric series.

## 9. Data Cleaning & Feature Engineering

Implemented features:

- simple and log returns;
- rolling annualised volatility;
- skip-period momentum;
- rolling price z-scores;
- fast and slow moving averages;
- drawdown paths;
- strategy-return correlations.

Important controls:

- signals use historical rolling windows;
- positions are shifted by at least one period before returns are earned;
- missing feature values produce zero exposure rather than artificial trades;
- long-only weights cannot exceed 100% gross exposure;
- position caps leave residual capital as cash when diversification is insufficient.

## 10. Core Models/Algorithms

### A. Cross-Sectional Momentum

```text
score(i,t) = P(i,t-skip) / P(i,t-lookback) - 1
```

The highest-ranked assets with positive momentum are selected. Weights are equalised, capped and held until the next rebalance.

### B. Stateful Mean Reversion

```text
z(i,t) = [P(i,t) - rolling_mean(i,t)] / rolling_std(i,t)
```

A long position opens after a sufficiently negative z-score and remains open until the deviation moves close to normal. This avoids unrealistic daily signal flipping.

### C. Volatility-Adjusted Trend

```text
trend(i,t) = 1 if MA_fast(i,t) > MA_slow(i,t), otherwise 0
raw_weight(i,t) = trend(i,t) / annualised_volatility(i,t)
```

The model follows positive trends while reducing concentration in high-volatility assets.

### D. Backtesting Algorithm

```text
executed_weight(t) = target_weight(t - execution_lag)
gross_return(t) = sum_i executed_weight(i,t) * asset_return(i,t)
trading_fraction(t) = sum_i |weight(i,t) - weight(i,t-1)|
net_return(t) = gross_return(t) - trading_fraction(t) * cost_rate
```

### E. Stress Testing

For each named historical interval, the platform calculates cumulative return, annualised volatility, maximum drawdown and worst daily return.

## 11. Visualisations & Dashboard Components

- Growth-of-100 strategy comparison
- Underwater drawdown chart
- Rolling Sharpe ratio
- Strategy allocation area chart
- Strategy return correlation heat map
- Risk–return scatterplot
- Monthly return heat map
- Gross-versus-net transaction-cost comparison
- Stress-period result table
- Data-quality summary

All charts use Plotly for interactive hover, zoom and export functionality.

## 12. Performance Metrics

- Total return
- Compound annual growth rate
- Annualised volatility
- Sharpe ratio
- Sortino ratio
- Maximum drawdown
- Calmar ratio
- Historical Value at Risk at 95%
- Expected Shortfall at 95%
- Beta
- Annualised alpha
- Information ratio
- Positive-day rate
- Best and worst day
- Annualised turnover

Metrics are presented on **net returns after estimated transaction costs**.

## 13. Final Deliverables

- Self-contained Google Colab notebook
- Modular Python source package
- Automated tests
- Reproducible configuration object
- Clean market-data export
- Daily strategy-return export
- Equity-curve export
- Performance-metrics table
- Stress-test table
- Strategy-weight files
- Automated Markdown research summary
- GitHub-ready README and licence

## 14. Resume Description

**QuantLab — Multi-Strategy Quantitative Research Platform**  
Developed a Python-based quantitative research platform to construct and compare momentum, mean-reversion and volatility-adjusted trend strategies across multi-asset portfolios. Engineered reusable data-validation, feature-generation, portfolio-construction and backtesting modules with execution lag, transaction costs, position limits, stress testing and automated risk reporting. Evaluated strategies using Sharpe, Sortino, drawdown, VaR, Expected Shortfall, alpha, beta and turnover metrics, and produced interactive Plotly dashboards and reproducible GitHub deliverables.

## 15. Potential Upgrades

1. Walk-forward parameter selection using nested time-series validation.
2. Point-in-time equity universes with delisted securities.
3. Fundamental factors from SEC EDGAR XBRL data.
4. Regime detection using FRED macroeconomic features and Hidden Markov Models.
5. Black–Litterman and constrained mean-variance allocation.
6. Volatility targeting at portfolio level.
7. Short-selling, borrow fees and leverage constraints.
8. Corporate-action and dividend audit controls.
9. Limit-order and market-impact execution simulation.
10. Intraday Polygon data and market-microstructure features.
11. MLflow or Weights & Biases experiment tracking.
12. Streamlit or Dash web interface.
13. Docker container, CI tests and scheduled data refresh.
14. Live paper-trading adapter with strict kill switches.

## Key Research Limitations

- Results may contain universe-selection and survivorship bias.
- Strategy parameters are illustrative and may be overfit.
- End-of-day price data cannot model intraday execution quality.
- Flat trading-cost assumptions simplify liquidity and market impact.
- Historical stress performance does not guarantee future resilience.
- Tax, financing, borrow and operational risks are outside the current model.

## Licence

MIT Licence. See `LICENSE`.
