"""Configuration objects for QuantLab."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence


@dataclass(frozen=True)
class ResearchConfig:
    """Central configuration for a reproducible research run."""

    tickers: Sequence[str] = field(
        default_factory=lambda: ("SPY", "QQQ", "TLT", "GLD", "EEM")
    )
    benchmark: str = "SPY"
    start_date: str = "2015-01-01"
    end_date: str | None = None
    interval: str = "1d"
    initial_capital: float = 100_000.0
    transaction_cost_bps: float = 5.0
    slippage_bps: float = 2.0
    rebalance_frequency: str = "M"
    annual_risk_free_rate: float = 0.03
    periods_per_year: int = 252
    execution_lag: int = 1
    min_history: int = 252

    def __post_init__(self) -> None:
        cleaned = tuple(dict.fromkeys(str(t).strip().upper() for t in self.tickers if str(t).strip()))
        if not cleaned:
            raise ValueError("At least one ticker is required.")
        object.__setattr__(self, "tickers", cleaned)
        object.__setattr__(self, "benchmark", self.benchmark.strip().upper())

        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be positive.")
        if self.transaction_cost_bps < 0 or self.slippage_bps < 0:
            raise ValueError("Trading costs cannot be negative.")
        if self.execution_lag < 1:
            raise ValueError("execution_lag must be at least one period to reduce look-ahead bias.")
        if self.periods_per_year <= 0:
            raise ValueError("periods_per_year must be positive.")

    @property
    def trading_cost_rate(self) -> float:
        """Combined one-way transaction cost and slippage rate."""
        return (self.transaction_cost_bps + self.slippage_bps) / 10_000.0
