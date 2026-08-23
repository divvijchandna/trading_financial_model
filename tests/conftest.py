"""
Shared test fixtures.

pytest finds this file automatically. Anything decorated with
@pytest.fixture can be used by any test simply by naming it as an
argument - no import required.

Most tests run on synthetic data built here rather than on real
downloads. Synthetic data is fast, deterministic, and lets a test set up
the exact situation it wants to check, such as a gap on one date. Tests
that genuinely need the real feature table are marked "realdata" and
skip cleanly when it has not been built yet.
"""

import numpy as np
import pandas as pd
import pytest

from data_pipeline import config

TICKERS = ["AAA.NS", "BBB.NS", "CCC.NS", "DDD.NS"]


def build_panel(n_days: int = 400, tickers=None, seed: int = 42):
    """
    Generate a long-format OHLCV panel resembling the real one.

    Each ticker follows a geometric random walk from a different price
    level, so tests face the same wide cross-sectional price spread the
    real universe has.

    :param n_days: (int) trading days to generate
    :param tickers: (list) symbols, defaulting to four synthetic names
    :param seed: (int) rng seed, fixed so runs are reproducible
    :return: (df) pandas dataframe with date, tic and OHLCV columns
    """
    tickers = list(tickers or TICKERS)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    rng = np.random.default_rng(seed)

    frames = []
    for i, tic in enumerate(tickers):
        # Deliberately different price levels: 100, 1000, 10000, 300.
        level = 100.0 * (10**i if i < 3 else 3)
        close = level * np.exp(np.cumsum(rng.normal(0.0004, 0.015, n_days)))
        high = close * (1.0 + rng.uniform(0.0, 0.01, n_days))
        low = close * (1.0 - rng.uniform(0.0, 0.01, n_days))
        opens = low + (high - low) * rng.uniform(0.0, 1.0, n_days)

        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "tic": tic,
                    "open": opens,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": rng.integers(10**5, 10**6, n_days),
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def panel():
    """Synthetic long-format OHLCV panel, 400 days x 4 tickers."""
    return build_panel()


@pytest.fixture
def make_panel():
    """
    The panel builder itself, for tests wanting a custom shape.

    Handing back the function rather than a frame lets a test choose its
    own day count or ticker list. Exposed as a fixture rather than
    imported from this module directly, because conftest.py is loaded by
    pytest through a private path and importing it by name only works
    under some invocations.
    """
    return build_panel


@pytest.fixture
def tickers():
    """The synthetic panel's ticker list."""
    return list(TICKERS)


@pytest.fixture(scope="session")
def real_features():
    """
    The actual processed feature table.

    Session-scoped, so the file is read once for the whole run rather
    than once per test.
    """
    if not config.FEATURES_FILE.exists():
        pytest.skip(
            "No feature table; run "
            "'python -m data_pipeline.modules.preprocessor' first."
        )
    from data_pipeline.modules.preprocessor import load_features

    return load_features()
