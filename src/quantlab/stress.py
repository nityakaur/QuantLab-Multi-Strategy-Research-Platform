"""Historical stress-window analysis."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .features import drawdown_from_returns


DEFAULT_STRESS_PERIODS: dict[str, tuple[str, str]] = {
    "COVID Selloff": ("2020-02-19", "2020-03-23"),
    "2022 Risk-Off": ("2022-01-03", "2022-10-12"),
    "US Banking Stress": ("2023-03-08", "2023-03-24"),
}


def stress_test(
    returns: pd.DataFrame,
    periods: Mapping[str, tuple[str, str]] | None = None,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    periods = dict(periods or DEFAULT_STRESS_PERIODS)
    records: list[dict[str, object]] = []

    for period_name, (start, end) in periods.items():
        sample = returns.loc[start:end]
        if sample.empty:
            continue
        for strategy in sample.columns:
            series = sample[strategy].dropna()
            if series.empty:
                continue
            records.append(
                {
                    "Stress Period": period_name,
                    "Strategy": strategy,
                    "Start": series.index.min(),
                    "End": series.index.max(),
                    "Cumulative Return": float((1.0 + series).prod() - 1.0),
                    "Annualized Volatility": float(series.std(ddof=1) * np.sqrt(periods_per_year)),
                    "Maximum Drawdown": float(drawdown_from_returns(series).min()),
                    "Worst Day": float(series.min()),
                }
            )

    if not records:
        return pd.DataFrame(
            columns=[
                "Stress Period",
                "Strategy",
                "Start",
                "End",
                "Cumulative Return",
                "Annualized Volatility",
                "Maximum Drawdown",
                "Worst Day",
            ]
        )
    return pd.DataFrame.from_records(records).set_index(["Stress Period", "Strategy"])
