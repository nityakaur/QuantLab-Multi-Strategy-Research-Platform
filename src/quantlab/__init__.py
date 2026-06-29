"""QuantLab: a reusable multi-strategy quantitative research toolkit."""

from .backtest import BacktestEngine, BacktestResult
from .config import ResearchConfig
from .data import DataDownloadError, DataQualityReport, FredDataLoader, MarketDataLoader
from .metrics import metrics_table, performance_metrics, rolling_sharpe
from .report import export_research_outputs
from .strategies import MeanReversionStrategy, MomentumStrategy, VolatilityAdjustedTrendStrategy
from .stress import DEFAULT_STRESS_PERIODS, stress_test

__all__ = [
    "BacktestEngine",
    "BacktestResult",
    "ResearchConfig",
    "DataDownloadError",
    "DataQualityReport",
    "FredDataLoader",
    "MarketDataLoader",
    "metrics_table",
    "performance_metrics",
    "rolling_sharpe",
    "export_research_outputs",
    "MeanReversionStrategy",
    "MomentumStrategy",
    "VolatilityAdjustedTrendStrategy",
    "DEFAULT_STRESS_PERIODS",
    "stress_test",
]
