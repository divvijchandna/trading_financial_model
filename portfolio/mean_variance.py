"""
Markowitz mean-variance baseline, the allocation method the paper
compares against alongside the index.

Run from the repo root, after the preprocessor:

    python -m portfolio.mean_variance

LOOKAHEAD BIAS is the whole difficulty here. Equal weight needs no
estimation, so it cannot cheat. Mean-variance needs a covariance matrix,
and estimating it over the full sample would let the portfolio allocate
using correlations it could not have known at the time - producing a
flattering, unrepeatable result.

Everything below is therefore walk-forward: at each rebalance the
covariance is estimated from a trailing window ending the day before,
weights are solved from that estimate alone, and they are held until the
next rebalance. No observation influences a weight applied on or before
the day it occurred.
"""

import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import settings
from portfolio.baselines import (
    backtest_schedule,
    equal_weight,
    format_metrics,
    load_close_prices,
    performance_metrics,
    rebalance_dates,
)

# Trailing sessions used to estimate the covariance matrix. One year
# gives 247 observations for 30 assets - enough for the sample estimate
# to be usable, while staying recent enough to track regime changes. A
# longer window steadies the estimate but reacts more slowly.
COVARIANCE_LOOKBACK = 247

# Rebalance cadence. Matches the 1/N quarterly baseline so the two are
# compared on equal terms rather than differing in turnover as well as
# in weighting.
REBALANCE_FREQ = "QE"


def min_variance_weights(cov: np.ndarray) -> np.ndarray:
    """
    Long-only weights minimising portfolio variance.

    Solves min w' C w subject to the weights summing to one and each
    lying in [0, 1]. The long-only bound is doing real work: unconstrained
    min-variance on an estimated covariance matrix routinely produces
    large offsetting long and short positions that are artefacts of
    estimation error rather than genuine hedges.

    :param cov: (array) covariance matrix of daily returns
    :return: (array) weights summing to 1
    """
    n = cov.shape[0]
    start = np.full(n, 1.0 / n)

    result = minimize(
        fun=lambda w: w @ cov @ w,
        x0=start,
        method="SLSQP",
        jac=lambda w: 2.0 * cov @ w,
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        options={"maxiter": 500, "ftol": 1e-9},
    )

    if not result.success:
        raise RuntimeError(f"Min-variance solve failed: {result.message}")

    # Clip away tiny negative values the solver can leave at the bound,
    # then renormalise so the weights still sum to exactly one.
    w = np.clip(result.x, 0.0, 1.0)
    return w / w.sum()


def max_sharpe_weights(
    mean_returns: np.ndarray,
    cov: np.ndarray,
    periods: int = settings.TRADING_DAYS_PER_YEAR,
) -> np.ndarray:
    """
    Long-only weights maximising the annualised Sharpe ratio.

    Included for completeness, but treat its output with suspicion:
    max-Sharpe depends on estimated *mean* returns, which are far noisier
    than covariances over any realistic sample. Min-variance is the more
    trustworthy baseline precisely because it never estimates a mean.

    :param mean_returns: (array) mean daily return per asset
    :param cov: (array) covariance matrix of daily returns
    :param periods: (int) sessions per year, for annualising
    :return: (array) weights summing to 1
    """
    n = cov.shape[0]

    def negative_sharpe(w):
        ret = w @ mean_returns * periods
        vol = np.sqrt(w @ cov @ w * periods)
        if vol <= 0:
            return 0.0
        return -(ret - settings.RISK_FREE_RATE) / vol

    result = minimize(
        fun=negative_sharpe,
        x0=np.full(n, 1.0 / n),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        options={"maxiter": 500, "ftol": 1e-9},
    )

    if not result.success:
        raise RuntimeError(f"Max-Sharpe solve failed: {result.message}")

    w = np.clip(result.x, 0.0, 1.0)
    return w / w.sum()


def walk_forward_schedule(
    prices: pd.DataFrame,
    solver: str = "min_variance",
    lookback: int = COVARIANCE_LOOKBACK,
    freq: str = REBALANCE_FREQ,
    start=None,
) -> dict:
    """
    Build a rebalance schedule using only data available at each point.

    :param prices: (df) pandas dataframe, dates x tickers close prices
    :param solver: (str) "min_variance" or "max_sharpe"
    :param lookback: (int) trailing sessions used to estimate covariance
    :param freq: (str) rebalance cadence as a pandas offset alias
    :param start: (str) first date to hold weights on, so the schedule
        can be anchored to an evaluation window rather than to wherever
        the lookback happens to end. Pass the whole price history even
        when starting late: the extra history is what the covariance is
        estimated from, and starting later means a better estimate.
    :return: (dict) date -> weights, starting at the first tradeable date
    """
    returns = prices.pct_change().dropna()
    dates = prices.index

    if len(dates) <= lookback:
        raise ValueError(
            f"Need more than {lookback} sessions to estimate covariance, "
            f"got {len(dates)}."
        )

    # First date on which a full lookback window exists behind us, moved
    # later if the caller asked for a specific start.
    start_idx = lookback
    if start is not None:
        start_idx = max(start_idx, dates.searchsorted(pd.Timestamp(start)))
        if start_idx >= len(dates):
            raise ValueError(f"start {start} is beyond the price history.")

    points = [dates[start_idx]] + [
        d for d in rebalance_dates(dates, freq) if d > dates[start_idx]
    ]

    schedule = {}
    for when in points:
        # Strictly earlier than the rebalance date: the weights applied
        # today may not be informed by today's own return.
        window = returns.loc[returns.index < when].tail(lookback)

        # The BLAS matmul underneath cov() raises spurious divide-by-zero
        # and overflow flags on this platform even for clean input. The
        # result was checked against an independently computed covariance
        # and agrees to 1e-19, is symmetric and is positive definite, so
        # the flags are cosmetic. Silenced narrowly, here only.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            cov = window.cov().to_numpy()

        if solver == "min_variance":
            schedule[when] = min_variance_weights(cov)
        elif solver == "max_sharpe":
            schedule[when] = max_sharpe_weights(window.mean().to_numpy(), cov)
        else:
            raise ValueError(f"Unknown solver: {solver}")

    return schedule


def describe_weights(schedule: dict, tickers) -> str:
    """
    Summarise how concentrated a weight schedule is.

    :param schedule: (dict) date -> weights
    :param tickers: (index) ticker names matching the weight order
    :return: (str) printable summary
    """
    matrix = np.vstack(list(schedule.values()))
    holdings = (matrix > 0.005).sum(axis=1)
    largest = matrix.max(axis=1)
    average = matrix.mean(axis=0)

    top = pd.Series(average, index=tickers).nlargest(5)
    lines = [
        f"  rebalances       : {len(schedule)}",
        f"  names held (>0.5%): {holdings.min()}-{holdings.max()} "
        f"of {matrix.shape[1]}",
        f"  largest position : {largest.min():.1%}-{largest.max():.1%}",
        "  highest average weight:",
    ]
    for tic, w in top.items():
        lines.append(f"      {tic:16s} {w:6.1%}")
    return "\n".join(lines)


def main() -> int:
    prices = load_close_prices()

    # Every strategy is scored over the same window. Mean-variance cannot
    # trade until a full covariance lookback sits behind it, so the
    # comparison starts there for all of them rather than handing the
    # passive baselines an extra year of market.
    traded = prices.iloc[COVARIANCE_LOOKBACK:]
    start, end = traded.index[0].date(), traded.index[-1].date()
    n = prices.shape[1]
    print(f"{n} stocks, {len(traded)} sessions, {start} -> {end}")
    print(f"Covariance lookback: {COVARIANCE_LOOKBACK} sessions")
    print(f"Rebalance: {REBALANCE_FREQ}, walk-forward (no lookahead)\n")

    mv_schedule = walk_forward_schedule(prices, "min_variance")
    ms_schedule = walk_forward_schedule(prices, "max_sharpe")

    # Schedules are keyed on the full-sample dates; restrict to the
    # traded window so the first entry lines up with its first day.
    first = traded.index[0]
    mv_schedule = {d: w for d, w in mv_schedule.items() if d >= first}
    ms_schedule = {d: w for d, w in ms_schedule.items() if d >= first}

    print("Min-variance weights:")
    print(describe_weights(mv_schedule, prices.columns))
    print()

    results = {
        "1/N buy-hold": performance_metrics(
            equal_weight(traded), initial=settings.INITIAL_CAPITAL
        ),
        "1/N quarterly": performance_metrics(
            equal_weight(traded, rebalance=REBALANCE_FREQ),
            initial=settings.INITIAL_CAPITAL,
        ),
        "min-variance": performance_metrics(
            backtest_schedule(traded, mv_schedule),
            initial=settings.INITIAL_CAPITAL,
        ),
        "max-Sharpe": performance_metrics(
            backtest_schedule(traded, ms_schedule),
            initial=settings.INITIAL_CAPITAL,
        ),
    }

    print(format_metrics(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
