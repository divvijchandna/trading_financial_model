"""
Tests for the pooled comparison's statistics.
"""

import numpy as np
import pandas as pd
import pytest

import settings
from rl.compare import (
    bootstrap_sharpe_diff,
    combine,
    volatility_matched,
    yearly,
)


@pytest.fixture
def curve():
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2019-01-01", "2020-12-31")
    returns = rng.normal(0.0005, 0.012, len(dates))
    return pd.Series(
        settings.INITIAL_CAPITAL * np.cumprod(1.0 + returns), index=dates
    )


def annual_vol(series):
    daily = series.pct_change().dropna()
    return daily.std() * np.sqrt(settings.TRADING_DAYS_PER_YEAR)


def test_volatility_matching_hits_the_target(curve):
    target = annual_vol(curve) * 0.5
    matched, fraction = volatility_matched(curve, target)
    assert annual_vol(matched) == pytest.approx(target, rel=1e-6)
    assert 0.0 < fraction < 1.0


def test_volatility_above_the_portfolio_stays_fully_invested(curve):
    matched, fraction = volatility_matched(curve, annual_vol(curve) * 2)
    assert fraction == 1.0
    pd.testing.assert_series_equal(matched, curve)


def test_identical_strategies_do_not_differ(curve):
    result = bootstrap_sharpe_diff(curve, curve)
    assert result["diff"] == 0.0
    assert result["p"] == 1.0


def test_a_clearly_better_strategy_is_significant(curve):
    # Same noise plus 0.2% a day: a Sharpe gap no resample can close.
    better = curve * np.cumprod(np.full(len(curve), 1.002))
    result = bootstrap_sharpe_diff(better, curve)
    assert result["diff"] > 0
    assert result["p"] < 0.01
    assert result["ci_low"] > 0


def test_years_chain_from_the_prior_close(curve):
    table = yearly(curve)
    assert list(table.index) == [2019, 2020]

    # Compounding the yearly returns recovers the whole-period return,
    # which only holds if no day falls between two years.
    growth = np.prod(1.0 + table["cumulative_return"].to_numpy())
    assert growth == pytest.approx(curve.iloc[-1] / settings.INITIAL_CAPITAL)


def test_combined_book_is_the_mean_of_the_seeds(curve):
    other = curve * 1.1
    log = pd.DataFrame(
        {"traded_value": 10.0, "cash": 5.0, "portfolio_value": 1.0},
        index=curve.index,
    )
    arm = {
        "curves": {"a": curve, "b": other},
        "activity": {"a": log, "b": log * 3},
    }
    equity, activity = combine(arm)
    pd.testing.assert_series_equal(
        equity, ((curve + other) / 2).rename("equity")
    )
    assert activity["traded_value"].eq(20.0).all()
    assert activity["cash"].eq(10.0).all()


def test_combined_book_has_no_log_if_any_seed_lacks_one(curve):
    log = pd.DataFrame({"traded_value": 1.0, "cash": 1.0}, index=curve.index)
    arm = {
        "curves": {"a": curve, "b": curve},
        "activity": {"a": log, "b": None},
    }
    assert combine(arm)[1] is None
