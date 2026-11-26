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

    python -m portfolio.baselines

The backtest engine and metrics here are written against an arbitrary
weight vector so the mean-variance portfolio can reuse them.
"""

import sys

import numpy as np
import pandas as pd

import settings
from data_pipeline.modules.preprocessor import load_features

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


def rebalance_dates(dates: pd.DatetimeIndex, freq: str) -> list:
    """
    Real trading days on which to rebalance, at the given cadence.

    Resamples the dates onto themselves so each period yields a session
    the market was actually open on. Using period boundaries directly
    would produce calendar dates that never traded, including one past
    the end of the sample.

    :param dates: (index) the sample's trading days
    :param freq: (str) pandas offset alias such as "QE"
    :return: (list) rebalance dates, excluding the first day
    """
    marks = pd.Series(dates, index=dates).resample(freq).last()
    return [d for d in marks.dropna() if d != dates[0]]


def backtest_schedule(
    prices: pd.DataFrame,
    schedule: dict,
    initial_capital: float = settings.INITIAL_CAPITAL,
    cost_pct: float = settings.TRANSACTION_COST_PCT,
    in_cash=None,
    detail: bool = False,
):
    """
    Track a portfolio whose target weights change over time.

    Positions are held in whole rupees rather than whole shares, which
    slightly favours every passive baseline over a real implementation.
    The agent is not held to that standard either, so the comparison
    stays even.

    An optional cash overlay applies the agent's turbulence gate to a
    passive strategy, so the gate's effect can be separated from the
    agent's. On a flagged day the whole book is sold at that day's close
    and held as cash; on the first calm day after, it is bought back at
    the strategy's current target weights. A rebalance falling on a
    flagged day is deferred to that re-entry. Buy-and-hold therefore
    re-enters at its original weights, not the drifted ones it exited
    with - the overlay is a halt-and-restart, as it is for the agent.

    :param prices: (df) pandas dataframe, dates x tickers close prices
    :param schedule: (dict) date -> target weight array. Must include the
        first date in prices; on every other listed date the portfolio is
        traded back to the weights given there.
    :param initial_capital: (float) starting capital
    :param cost_pct: (float) fraction charged on each trade's value
    :param in_cash: (array) one bool per date, True where the portfolio
        must be out of the market, or None for no overlay
    :param detail: (bool) return the activity behind the curve as well
    :return: (series) portfolio value indexed by date or, with detail,
        a frame of equity, traded_value (rupees bought plus sold that
        day, before costs) and cash
    """
    dates = prices.index
    px = prices.to_numpy(dtype=float)
    n_tickers = prices.shape[1]

    if dates[0] not in schedule:
        raise ValueError("Schedule must define weights for the first date.")

    if in_cash is None:
        in_cash = np.zeros(len(dates), dtype=bool)
    in_cash = np.asarray(in_cash, dtype=bool)
    if in_cash.shape != (len(dates),):
        raise ValueError(
            f"Expected one cash flag per date ({len(dates)}), "
            f"got {in_cash.shape[0]}."
        )

    for when, weights in schedule.items():
        w = np.asarray(weights, dtype=float)
        if w.shape != (n_tickers,):
            raise ValueError(
                f"Expected {n_tickers} weights at {when}, got {w.shape[0]}."
            )
        total = w.sum()
        if not np.isclose(total, 1.0):
            raise ValueError(f"Weights at {when} sum to {total:.6f}, not 1.")

    target = np.asarray(schedule[dates[0]], dtype=float)
    shares = np.zeros(n_tickers)
    cash = initial_capital
    invested = False
    traded = np.zeros(len(dates))
    held_cash = np.empty(len(dates))

    if not in_cash[0]:
        # Entry is a trade like any other, so it pays the same cost.
        capital = initial_capital * (1.0 - cost_pct)
        shares = capital * target / px[0]
        cash = 0.0
        invested = True
        traded[0] = capital

    equity = np.empty(len(dates))
    equity[0] = cash + shares @ px[0]
    held_cash[0] = cash

    for t in range(1, len(dates)):
        value = cash + shares @ px[t]

        scheduled = schedule.get(dates[t])
        if scheduled is not None:
            target = np.asarray(scheduled, dtype=float)

        if in_cash[t]:
            if invested:
                traded[t] = shares @ px[t]
                value -= traded[t] * cost_pct
                shares = np.zeros(n_tickers)
                cash = value
                invested = False
        elif scheduled is not None or not invested:
            target_shares = value * target / px[t]
            turnover = np.abs(target_shares - shares) @ px[t]
            traded[t] = turnover
            value -= turnover * cost_pct
            shares = value * target / px[t]
            cash = 0.0
            invested = True

        equity[t] = value
        held_cash[t] = cash

    if detail:
        return pd.DataFrame(
            {"equity": equity, "traded_value": traded, "cash": held_cash},
            index=dates,
        )
    return pd.Series(equity, index=dates, name="equity")


def backtest_weights(
    prices: pd.DataFrame,
    weights,
    initial_capital: float = settings.INITIAL_CAPITAL,
    cost_pct: float = settings.TRANSACTION_COST_PCT,
    rebalance: str = None,
    in_cash=None,
    detail: bool = False,
):
    """
    Track a portfolio held at one fixed set of target weights.

    :param prices: (df) pandas dataframe, dates x tickers close prices
    :param weights: (array) target weight per ticker, summing to 1
    :param initial_capital: (float) starting capital
    :param cost_pct: (float) fraction charged on each trade's value
    :param rebalance: (str) pandas offset alias such as "QE" to reset to
        target weights on that cadence, or None to buy and hold
    :param in_cash: (array) cash overlay, as for backtest_schedule
    :param detail: (bool) as for backtest_schedule
    :return: (series) portfolio value indexed by date, or a frame
    """
    schedule = {prices.index[0]: weights}
    if rebalance is not None:
        for when in rebalance_dates(prices.index, rebalance):
            schedule[when] = weights

    return backtest_schedule(
        prices,
        schedule,
        initial_capital,
        cost_pct,
        in_cash=in_cash,
        detail=detail,
    )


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

    # Elapsed time is the number of steps between observations, not the
    # number of observations: N daily closes span N-1 days of returns.
    # Counting points instead overstates the horizon by one day and so
    # understates the annualised return.
    years = (len(equity) - 1) / periods
    if years <= 0:
        raise ValueError("Need at least two observations to annualise.")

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


def equal_weight(
    prices: pd.DataFrame,
    rebalance: str = None,
    in_cash=None,
    detail: bool = False,
):
    """
    Equal-weight (1/N) portfolio over every ticker in the price matrix.

    :param prices: (df) pandas dataframe, dates x tickers close prices
    :param rebalance: (str) offset alias, or None to buy and hold
    :param in_cash: (array) cash overlay, as for backtest_schedule
    :param detail: (bool) as for backtest_schedule
    :return: (series) portfolio value indexed by date, or a frame
    """
    n = prices.shape[1]
    return backtest_weights(
        prices,
        np.full(n, 1.0 / n),
        rebalance=rebalance,
        in_cash=in_cash,
        detail=detail,
    )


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
