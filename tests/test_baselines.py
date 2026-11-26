"""
Tests for the baseline backtester's turbulence-gate cash overlay.
"""

import numpy as np
import pandas as pd
import pytest

from portfolio.baselines import backtest_schedule

COST = 0.001


@pytest.fixture
def prices():
    dates = pd.bdate_range("2020-01-01", periods=6)
    return pd.DataFrame(
        {
            "A": [100.0, 110.0, 90.0, 80.0, 95.0, 100.0],
            "B": [50.0, 52.0, 48.0, 40.0, 45.0, 50.0],
        },
        index=dates,
    )


def run(prices, schedule, in_cash=None):
    return backtest_schedule(
        prices,
        schedule,
        initial_capital=1000.0,
        cost_pct=COST,
        in_cash=in_cash,
    )


def test_no_overlay_matches_an_all_false_overlay(prices):
    schedule = {prices.index[0]: np.array([0.5, 0.5])}
    plain = run(prices, schedule)
    flagged = run(prices, schedule, in_cash=np.zeros(len(prices), bool))
    pd.testing.assert_series_equal(plain, flagged)


def test_value_is_frozen_while_in_cash(prices):
    schedule = {prices.index[0]: np.array([0.5, 0.5])}
    mask = np.array([False, True, True, True, False, False])
    curve = run(prices, schedule, in_cash=mask)

    # Exit at day 1's close, paying cost once; then flat until re-entry.
    held = run(prices, schedule).iloc[1]
    exit_value = held * (1.0 - COST)
    assert curve.iloc[1] == pytest.approx(exit_value)
    assert curve.iloc[2] == pytest.approx(exit_value)
    assert curve.iloc[3] == pytest.approx(exit_value)


def test_reentry_buys_back_at_target_weights(prices):
    schedule = {prices.index[0]: np.array([0.5, 0.5])}
    mask = np.array([False, True, False, False, False, False])
    curve = run(prices, schedule, in_cash=mask)

    reentry = curve.iloc[1] * (1.0 - COST)
    assert curve.iloc[2] == pytest.approx(reentry)

    # Half the money in each stock from day 2's prices onward.
    shares = reentry * 0.5 / prices.iloc[2].to_numpy()
    assert curve.iloc[4] == pytest.approx(shares @ prices.iloc[4].to_numpy())


def test_starting_flagged_stays_in_cash_without_cost(prices):
    schedule = {prices.index[0]: np.array([0.5, 0.5])}
    mask = np.array([True, True, False, False, False, False])
    curve = run(prices, schedule, in_cash=mask)
    assert curve.iloc[0] == pytest.approx(1000.0)
    assert curve.iloc[1] == pytest.approx(1000.0)


def test_rebalance_on_a_flagged_day_is_deferred_to_reentry(prices):
    schedule = {
        prices.index[0]: np.array([0.5, 0.5]),
        prices.index[2]: np.array([1.0, 0.0]),
    }
    mask = np.array([False, False, True, False, False, False])
    curve = run(prices, schedule, in_cash=mask)

    # Re-enters on day 3 into the day-2 target: all stock A.
    reentry = curve.iloc[2] * (1.0 - COST)
    shares_a = reentry / prices["A"].iloc[3]
    assert curve.iloc[5] == pytest.approx(shares_a * prices["A"].iloc[5])


def test_overlay_length_is_checked(prices):
    schedule = {prices.index[0]: np.array([0.5, 0.5])}
    with pytest.raises(ValueError, match="cash flag"):
        run(prices, schedule, in_cash=[False, True])


def test_detail_logs_every_trade_and_the_cash(prices):
    schedule = {prices.index[0]: np.array([0.5, 0.5])}
    mask = np.array([False, False, True, False, False, False])
    book = backtest_schedule(
        prices,
        schedule,
        initial_capital=1000.0,
        cost_pct=COST,
        in_cash=mask,
        detail=True,
    )

    assert list(book.columns) == ["equity", "traded_value", "cash"]
    pd.testing.assert_series_equal(
        book["equity"], run(prices, schedule, in_cash=mask)
    )
    # Entry, exit and re-entry are the only trades.
    assert (book["traded_value"] > 0).tolist() == [
        True,
        False,
        True,
        True,
        False,
        False,
    ]
    assert book["traded_value"].iloc[0] == pytest.approx(1000.0 * (1 - COST))
    assert book["cash"].iloc[2] == pytest.approx(book["equity"].iloc[2])
    assert book["cash"].drop(book.index[2]).eq(0.0).all()
