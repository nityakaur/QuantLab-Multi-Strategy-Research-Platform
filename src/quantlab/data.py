"""Market and macroeconomic data access with validation and clear failures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import requests


class DataDownloadError(RuntimeError):
    """Raised when an external data request cannot produce usable data."""


@dataclass(frozen=True)
class DataQualityReport:
    start: pd.Timestamp
    end: pd.Timestamp
    observations: int
    assets: int
    missing_before_cleaning: int
    missing_after_cleaning: int
    duplicate_dates_removed: int


class MarketDataLoader:
    """Download and clean adjusted market prices from Yahoo Finance via yfinance."""

    def __init__(self, max_forward_fill_days: int = 3, min_history: int = 252) -> None:
        self.max_forward_fill_days = max_forward_fill_days
        self.min_history = min_history

    def download_prices(
        self,
        tickers: Iterable[str],
        start: str,
        end: str | None = None,
        interval: str = "1d",
    ) -> tuple[pd.DataFrame, DataQualityReport]:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise DataDownloadError(
                "yfinance is not installed. Run `pip install yfinance`."
            ) from exc

        tickers = tuple(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))
        if not tickers:
            raise ValueError("No valid tickers were supplied.")

        try:
            raw = yf.download(
                tickers=list(tickers),
                start=start,
                end=end,
                interval=interval,
                auto_adjust=True,
                progress=False,
                group_by="column",
                threads=True,
            )
        except Exception as exc:  # External API/network errors vary by environment.
            raise DataDownloadError(f"Yahoo Finance request failed: {exc}") from exc

        if raw is None or raw.empty:
            raise DataDownloadError(
                "No market data were returned. Check the tickers, dates, network, and Yahoo availability."
            )

        prices = self._extract_close(raw, tickers)
        return self.clean_prices(prices)

    @staticmethod
    def _extract_close(raw: pd.DataFrame, tickers: tuple[str, ...]) -> pd.DataFrame:
        """Handle both single-level and MultiIndex yfinance responses."""
        if isinstance(raw.columns, pd.MultiIndex):
            level_zero = raw.columns.get_level_values(0)
            field = "Close" if "Close" in level_zero else "Adj Close"
            if field not in level_zero:
                raise DataDownloadError("Price response did not contain a Close field.")
            prices = raw[field].copy()
        else:
            field = "Close" if "Close" in raw.columns else "Adj Close"
            if field not in raw.columns:
                raise DataDownloadError("Price response did not contain a Close field.")
            prices = raw[[field]].copy()
            prices.columns = [tickers[0]]

        if isinstance(prices, pd.Series):
            prices = prices.to_frame(name=tickers[0])
        prices.columns = [str(c).upper() for c in prices.columns]
        return prices

    def clean_prices(self, prices: pd.DataFrame) -> tuple[pd.DataFrame, DataQualityReport]:
        if prices.empty:
            raise DataDownloadError("Cannot clean an empty price table.")

        frame = prices.copy()
        frame.index = pd.to_datetime(frame.index, errors="coerce")
        frame = frame.loc[~frame.index.isna()]
        duplicate_count = int(frame.index.duplicated(keep="last").sum())
        frame = frame.loc[~frame.index.duplicated(keep="last")].sort_index()
        frame = frame.apply(pd.to_numeric, errors="coerce")
        frame = frame.replace([np.inf, -np.inf], np.nan)

        missing_before = int(frame.isna().sum().sum())
        frame = frame.ffill(limit=self.max_forward_fill_days)
        frame = frame.dropna(axis=1, how="all").dropna(axis=0, how="any")
        frame = frame.loc[:, (frame > 0).all(axis=0)]
        missing_after = int(frame.isna().sum().sum())

        if frame.shape[1] == 0:
            raise DataDownloadError("All assets were removed during quality checks.")
        if len(frame) < self.min_history:
            raise DataDownloadError(
                f"Only {len(frame)} clean observations remain; at least {self.min_history} are required."
            )

        report = DataQualityReport(
            start=frame.index.min(),
            end=frame.index.max(),
            observations=len(frame),
            assets=frame.shape[1],
            missing_before_cleaning=missing_before,
            missing_after_cleaning=missing_after,
            duplicate_dates_removed=duplicate_count,
        )
        return frame.astype(float), report


class FredDataLoader:
    """Minimal official FRED API client for optional macro features."""

    BASE_URL = "https://api.stlouisfed.org/fred/series/observations"

    def __init__(self, api_key: str, timeout: int = 30) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("A FRED API key is required.")
        self.api_key = api_key.strip()
        self.timeout = timeout

    def get_series(
        self,
        series_id: str,
        start: str | None = None,
        end: str | None = None,
        frequency: str | None = None,
        aggregation_method: str = "eop",
    ) -> pd.Series:
        params: dict[str, str] = {
            "series_id": series_id,
            "api_key": self.api_key,
            "file_type": "json",
            "aggregation_method": aggregation_method,
        }
        if start:
            params["observation_start"] = start
        if end:
            params["observation_end"] = end
        if frequency:
            params["frequency"] = frequency

        try:
            response = requests.get(self.BASE_URL, params=params, timeout=self.timeout)
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise DataDownloadError(f"FRED request failed for {series_id}: {exc}") from exc

        observations = payload.get("observations", [])
        if not observations:
            raise DataDownloadError(f"FRED returned no observations for {series_id}.")

        frame = pd.DataFrame(observations)
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
        series = frame.dropna(subset=["date", "value"]).set_index("date")["value"]
        series.name = series_id
        return series.sort_index()
