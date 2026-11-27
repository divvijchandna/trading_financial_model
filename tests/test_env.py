"""
Tests for the trading environment's tilt action scheme.
"""

import numpy as np
import pandas as pd
import pytest

from data_pipeline.modules.preprocessor import INDICATORS
from rl import config as rl_config
from rl.env import StockTradingEnv, prepare_window
from rl.features import RELATIVE_FEATURES

CAPITAL = 1_000_000.0
COST = 0.001


def panel(prices: np.ndarray) -> pd.DataFrame:
    """A feature table from a days x stocks price matrix."""
    days, stocks = prices.shape
    dates = pd.bdate_range("2020-01-01", periods=days)
    rows = []
    for d in range(days):
        for s in range(stocks):
            row = {"date": dates[d], "tic": f"S{s}", "close": prices[d, s]}
            row.update({name: 0.0 for name in INDICATORS})
            rows.append(row)
    return prepare_window(pd.DataFrame(rows))


def make_env(prices, **kwargs):
    return StockTradingEnv(
        panel(np.asarray(prices, dtype=float)),
        initial_capital=CAPITAL,
        cost_pct=COST,
        action_mode="tilt",
        **kwargs,
    )


def weights(env):
    held = env.shares * env._prices[env.day]
    return held / env._portfolio_value()


FLAT = [[10.0, 20.0, 40.0]] * 5


def test_tilt_opens_fully_invested_at_equal_weight():
    env = make_env(FLAT)
    env.reset()
    assert weights(env) == pytest.approx(np.full(3, 1 / 3))
    assert env.balance == pytest.approx(0.0, abs=1e-6)
    # Entry pays its costs like any trade.
    assert env._portfolio_value() == pytest.approx(CAPITAL / (1 + COST))


def test_a_carried_book_is_kept_not_reinvested():
    env = make_env(FLAT, opening_shares=[100.0, 0.0, 0.0])
    env.reset()
    assert env.shares.tolist() == [100.0, 0.0, 0.0]
    assert env.traded_value == 0.0


def test_zero_action_on_flat_prices_trades_nothing():
    env = make_env(FLAT)
    env.reset()
    entry = env.traded_value
    for _ in range(3):
        env.step(np.zeros(3))
    assert env.traded_value == entry


def test_full_tilt_hits_the_band_edges():
    env = make_env(FLAT)
    env.reset()
    env.step(np.array([1.0, -1.0, 0.0]))

    k = rl_config.TILT_STRENGTH
    target = np.array([1 + k, 1 - k, 1.0])
    target /= target.sum()
    # Fees on the day's trades leave the last buy marginally short.
    assert weights(env) == pytest.approx(target, abs=2e-3)
    assert env.balance >= -1e-6  # float noise only


def test_gaps_inside_the_band_are_not_traded(monkeypatch):
    monkeypatch.setattr(rl_config, "TILT_NO_TRADE_BAND", 0.05)
    env = make_env(FLAT)
    env.reset()
    entry = env.traded_value

    # A 0.1 tilt moves each target by about 1.7% of the book: inside 5%.
    env.step(np.array([0.1, -0.1, 0.0]))
    assert env.traded_value == entry


def test_cash_never_goes_negative_through_moving_prices():
    rng = np.random.default_rng(0)
    prices = 50.0 * np.cumprod(1 + rng.normal(0, 0.03, (40, 3)), axis=0)
    env = make_env(prices)
    env.reset()
    done = False
    while not done:
        _, _, done, _, _ = env.step(rng.uniform(-1, 1, 3))
        assert env.balance >= -1e-6


def relative_panel(prices):
    df = panel(np.asarray(prices, dtype=float))
    rng = np.random.default_rng(3)
    for name in RELATIVE_FEATURES:
        df[name] = rng.normal(size=len(df))
    return df


def test_risk_reward_is_return_less_its_square(monkeypatch):
    monkeypatch.setattr(rl_config, "RISK_AVERSION", 5.0)
    prices = [[10.0, 10.0, 10.0], [11.0, 11.0, 11.0], [11.0, 11.0, 11.0]]
    env = make_env(prices, reward_mode="risk")
    env.reset()
    opening = env._portfolio_value()
    _, reward, _, _, _ = env.step(np.zeros(3))
    r = env._portfolio_value() / opening - 1.0
    assert r == pytest.approx(0.1)
    expected = (r - 5.0 * r**2) * rl_config.RISK_REWARD_SCALING
    assert reward == pytest.approx(expected)


def test_relative_observation_holds_weights_and_centred_ranks():
    env = StockTradingEnv(
        relative_panel(FLAT),
        initial_capital=CAPITAL,
        cost_pct=COST,
        action_mode="tilt",
        feature_set="relative",
    )
    obs, _ = env.reset()
    n, signals = 3, len(INDICATORS) + len(RELATIVE_FEATURES)
    assert obs.shape == (1 + n + n * signals,)
    assert env.observation_space.shape == obs.shape

    cash, held, ranks = obs[0], obs[1:][:n], obs[1:][n:]
    assert cash == pytest.approx(0.0, abs=1e-6)  # all invested
    assert held == pytest.approx(np.full(n, 1 / 3), abs=1e-6)
    ranks = ranks.reshape(signals, n)
    assert np.all(ranks >= -0.5) and np.all(ranks <= 0.5)


def test_relative_observation_needs_its_columns():
    with pytest.raises(ValueError, match="add_relative_features"):
        StockTradingEnv(panel(np.asarray(FLAT)), feature_set="relative")
