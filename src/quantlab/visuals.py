"""Interactive Plotly visualizations for research review and reporting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .features import drawdown_from_returns
from .metrics import rolling_sharpe


def equity_curve_chart(equity_curves: pd.DataFrame) -> go.Figure:
    normalized = equity_curves.div(equity_curves.iloc[0]).mul(100.0)
    figure = px.line(normalized, x=normalized.index, y=normalized.columns)
    figure.update_layout(
        title="Strategy Growth of 100",
        xaxis_title="Date",
        yaxis_title="Portfolio Value",
        legend_title="Strategy",
        hovermode="x unified",
        template="plotly_white",
    )
    return figure


def drawdown_chart(strategy_returns: pd.DataFrame) -> go.Figure:
    drawdowns = drawdown_from_returns(strategy_returns)
    figure = px.line(drawdowns, x=drawdowns.index, y=drawdowns.columns)
    figure.update_layout(
        title="Underwater Drawdown",
        xaxis_title="Date",
        yaxis_title="Drawdown",
        legend_title="Strategy",
        hovermode="x unified",
        template="plotly_white",
    )
    figure.update_yaxes(tickformat=".0%")
    return figure


def rolling_sharpe_chart(
    strategy_returns: pd.DataFrame,
    window: int = 126,
    annual_risk_free_rate: float = 0.03,
    periods_per_year: int = 252,
) -> go.Figure:
    values = rolling_sharpe(
        strategy_returns,
        window=window,
        annual_risk_free_rate=annual_risk_free_rate,
        periods_per_year=periods_per_year,
    )
    figure = px.line(values, x=values.index, y=values.columns)
    figure.add_hline(y=0.0, line_dash="dash")
    figure.update_layout(
        title=f"Rolling {window}-Period Sharpe Ratio",
        xaxis_title="Date",
        yaxis_title="Sharpe Ratio",
        legend_title="Strategy",
        hovermode="x unified",
        template="plotly_white",
    )
    return figure


def allocation_chart(weights: pd.DataFrame, title: str = "Portfolio Allocation") -> go.Figure:
    figure = px.area(weights, x=weights.index, y=weights.columns)
    figure.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Weight",
        legend_title="Asset",
        hovermode="x unified",
        template="plotly_white",
    )
    figure.update_yaxes(tickformat=".0%", range=[0, 1])
    return figure


def correlation_heatmap(strategy_returns: pd.DataFrame) -> go.Figure:
    correlations = strategy_returns.corr()
    figure = px.imshow(
        correlations,
        text_auto=".2f",
        zmin=-1,
        zmax=1,
        aspect="auto",
        labels={"color": "Correlation"},
    )
    figure.update_layout(title="Strategy Return Correlation", template="plotly_white")
    return figure


def risk_return_scatter(metrics: pd.DataFrame) -> go.Figure:
    data = metrics.reset_index(names="Strategy")
    figure = px.scatter(
        data,
        x="Annualized Volatility",
        y="CAGR",
        size=data["Sharpe Ratio"].abs().clip(lower=0.1),
        hover_name="Strategy",
        text="Strategy",
    )
    figure.update_traces(textposition="top center")
    figure.update_layout(
        title="Risk–Return Positioning",
        xaxis_title="Annualized Volatility",
        yaxis_title="Compound Annual Growth Rate",
        template="plotly_white",
    )
    figure.update_xaxes(tickformat=".0%")
    figure.update_yaxes(tickformat=".0%")
    return figure


def monthly_return_heatmap(returns: pd.Series, title: str | None = None) -> go.Figure:
    monthly = (1.0 + returns).resample("ME").prod() - 1.0
    table = monthly.to_frame("return")
    table["Year"] = table.index.year
    table["Month"] = table.index.month
    pivot = table.pivot(index="Year", columns="Month", values="return").reindex(columns=range(1, 13))
    pivot.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    figure = px.imshow(
        pivot,
        text_auto=".1%",
        aspect="auto",
        labels={"color": "Monthly Return"},
    )
    figure.update_layout(
        title=title or f"{returns.name or 'Strategy'} Monthly Returns",
        xaxis_title="Month",
        yaxis_title="Year",
        template="plotly_white",
    )
    return figure


def cost_impact_chart(gross_returns: pd.DataFrame, net_returns: pd.DataFrame) -> go.Figure:
    gross_terminal = (1.0 + gross_returns).prod() - 1.0
    net_terminal = (1.0 + net_returns).prod() - 1.0
    frame = pd.DataFrame({"Gross": gross_terminal, "Net": net_terminal}).reset_index(names="Strategy")
    melted = frame.melt(id_vars="Strategy", var_name="Return Type", value_name="Total Return")
    figure = px.bar(melted, x="Strategy", y="Total Return", barmode="group", color="Return Type")
    figure.update_layout(title="Transaction-Cost Impact", template="plotly_white")
    figure.update_yaxes(tickformat=".0%")
    return figure
