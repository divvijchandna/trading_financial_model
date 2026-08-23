"""
Passive portfolio baselines and the machinery to evaluate them.

The primary baseline is an equal-weight portfolio of the same 30 stocks
the RL agent trades. That is deliberately not the SENSEX index: the
index is float-cap weighted and rebalances semi-annually, dropping
laggards and adding winners, while the agent trades a fixed universe.
Measuring the agent against the index would blend "did the agent trade
well" with "did this fixed universe beat an evolving index". Equal
weight over the identical universe isolates the first question, and a
naive 1/N allocation is a famously hard benchmark to beat.

Run from the repo root, after the preprocessor:

    python portfolio/baselines.py

The backtest engine and metrics here are written against an arbitrary
weight vector so the mean-variance portfolio can reuse them.
"""

import os
import sys

import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "data_pipeline"))

import settings  # noqa: E402
from modules.preprocessor import load_features  # noqa: E402

METRIC_ORDER = [
    "cumulative_return",
    "annual_return",
    "annual_volatility",
    "sharpe_ratio",
    "max_drawdown",
]


def load_close_prices() -> pd.DataFrame:
    """
    Build a wide close-price matrix from the processed feature table.

    :return: (df) pandas dataframe indexed by date, one column per ticker
    """
    panel = load_features()
    prices = panel.pivot(index="date", columns="tic", values="close")
    prices = prices.sort_index()

    if prices.isna().any().any():
        raise ValueError(
            "Close-price matrix has gaps; the feature table should "
            "already be calendar-aligned."
        )
    return prices


def backtest_weights(
    prices: pd.DataFrame,
    weights,
    initial_capital: float = settings.INITIAL_CAPITAL,
    cost_pct: float = settings.TRANSACTION_COST_PCT,
    rebalance: str = None,
) -> pd.Series:
    """
    Track the value of a weighted portfolio through time.

    Positions are held in whole rupees rather than whole shares, which
    slightly favours every passive baseline over a real implementation.
    The agent is not held to that standard either, so the comparison
    stays even.

    :param prices: (df) pandas dataframe, dates x tickers close prices
    :param weights: (array) target weight per ticker, summing to 1
    :param initial_capital: (float) starting capital
    :param cost_pct: (float) fraction charged on each trade's value
    :param rebalance: (str) pandas offset alias such as "QE" to reset to
        target weights on that cadence, or None to buy and hold
    :return: (series) portfolio value indexed by date
    """
    w = np.asarray(weights, dtype=float)
    n_tickers = prices.shape[1]
    if w.shape != (n_tickers,):
        raise ValueError(f"Expected {n_tickers} weights, got {w.shape[0]}.")
    if not np.isclose(w.sum(), 1.0):
        raise ValueError(f"Weights must sum to 1, got {w.sum():.6f}.")

    px = prices.to_numpy(dtype=float)
    dates = prices.index

    # Entry is a trade like any other, so it pays the same cost.
    capital = initial_capital * (1.0 - cost_pct)
    shares = capital * w / px[0]

    rebal_dates = set()
    if rebalance is not None:
        # Resample the dates onto themselves so each period yields a real
        # trading day. Using the period boundaries directly would produce
        # calendar dates the market was never open on, including one past
        # the end of the sample.
        marks = pd.Series(dates, index=dates).resample(rebalance).last()
        rebal_dates = set(marks.dropna())
        rebal_dates.discard(dates[0])

    equity = np.empty(len(dates))
    equity[0] = shares @ px[0]

    for t in range(1, len(dates)):
        value = shares @ px[t]

        if dates[t] in rebal_dates:
            target_shares = value * w / px[t]
            turnover = np.abs(target_shares - shares) @ px[t]
            value -= turnover * cost_pct
            shares = value * w / px[t]

        equity[t] = value

    return pd.Series(equity, index=dates, name="equity")


def performance_metrics(equity: pd.Series, initial: float = None) -> dict:
    """
    Compute the five measures the paper reports.

    :param equity: (series) portfolio value indexed by date
    :param initial: (float) capital committed, defaulting to the first
        value of the curve; pass the pre-cost figure to have entry costs
        counted against the return
    :return: (dict) metric name -> value
    """
    if initial is None:
        initial = float(equity.iloc[0])

    periods = settings.TRADING_DAYS_PER_YEAR
    daily = equity.pct_change().dropna()
    years = len(equity) / periods

    total = float(equity.iloc[-1]) / initial
    annual_return = total ** (1.0 / years) - 1.0
    annual_vol = float(daily.std()) * np.sqrt(periods)

    sharpe = np.nan
    if annual_vol > 0:
        sharpe = (annual_return - settings.RISK_FREE_RATE) / annual_vol

    drawdown = equity / equity.cummax() - 1.0

    return {
        "cumulative_return": total - 1.0,
        "annual_return": annual_return,
        "annual_volatility": annual_vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": float(drawdown.min()),
    }


def equal_weight(prices: pd.DataFrame, rebalance: str = None) -> pd.Series:
    """
    Equal-weight (1/N) portfolio over every ticker in the price matrix.

    :param prices: (df) pandas dataframe, dates x tickers close prices
    :param rebalance: (str) offset alias, or None to buy and hold
    :return: (series) portfolio value indexed by date
    """
    n = prices.shape[1]
    return backtest_weights(prices, np.full(n, 1.0 / n), rebalance=rebalance)


def format_metrics(results: dict) -> str:
    """
    Render a name -> metrics mapping as an aligned table.

    :param results: (dict) strategy name -> metric dict
    :return: (str) printable table
    """
    names = list(results)
    width = max(len(n) for n in names)
    header = "metric".ljust(22) + "".join(n.rjust(width + 3) for n in names)
    lines = [header, "-" * len(header)]

    for metric in METRIC_ORDER:
        row = metric.replace("_", " ").ljust(22)
        for name in names:
            value = results[name][metric]
            if metric == "sharpe_ratio":
                cell = f"{value:.2f}"
            else:
                cell = f"{value:.1%}"
            row += cell.rjust(width + 3)
        lines.append(row)

    return "\n".join(lines)


def main() -> int:
    prices = load_close_prices()
    start, end = prices.index[0].date(), prices.index[-1].date()
    n = prices.shape[1]
    print(f"{n} stocks, {len(prices)} sessions, {start} -> {end}")
    print(f"Initial capital: {settings.INITIAL_CAPITAL:,}")
    print(f"Transaction cost: {settings.TRANSACTION_COST_PCT:.2%} per trade\n")

    # Buy-and-hold pays costs once and then drifts towards whichever
    # names run up; quarterly rebalancing holds the 1/N shape but pays
    # to do so. Reporting both keeps either from flattering the agent.
    results = {
        "1/N buy-hold": performance_metrics(
            equal_weight(prices), initial=settings.INITIAL_CAPITAL
        ),
        "1/N quarterly": performance_metrics(
            equal_weight(prices, rebalance="QE"),
            initial=settings.INITIAL_CAPITAL,
        ),
    }

    print(format_metrics(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
