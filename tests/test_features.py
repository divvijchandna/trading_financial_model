"""
Tests for the relative signals.
"""

import numpy as np
import pandas as pd
import pytest

from rl.features import MOMENTUM_LONG, MOMENTUM_SKIP, relative_signals


@pytest.fixture
def close():
    rng = np.random.default_rng(2)
    dates = pd.bdate_range("2018-01-01", periods=400)
    returns = rng.normal(0.0005, 0.015, (len(dates), 4))
    return pd.DataFrame(
        100.0 * np.cumprod(1.0 + returns, axis=0),
        index=dates,
        columns=list("ABCD"),
    )


def test_signals_do_not_look_ahead(close):
    cut = 300
    before = relative_signals(close)
    shocked = close.copy()
    shocked.iloc[cut:] *= 3.0  # rewrite the future
    after = relative_signals(shocked)
    for name in before:
        pd.testing.assert_frame_equal(
            before[name].iloc[:cut], after[name].iloc[:cut]
        )


def test_long_momentum_skips_the_latest_month(close):
    signal = relative_signals(close)["mom_12_1"]
    t = 350
    expected = (
        close.iloc[t - MOMENTUM_SKIP] / close.iloc[t - MOMENTUM_LONG] - 1.0
    )
    pd.testing.assert_series_equal(signal.iloc[t], expected, check_names=False)
