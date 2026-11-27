"""
Extra per-stock signals for the "relative" observation.

The stored feature table is left untouched, so runs on the basic
observation see exactly the data they always did. These signals are
computed on demand from the raw price files instead, which reach a year
further back than the feature table - its first year is spent warming
up the indicators - so even the longest look-back is defined from the
table's first day.

Every signal at date t uses closes up to and including t only.
"""

import pandas as pd

from data_pipeline import config as data_config
from data_pipeline.modules.preprocessor import align_calendar, build_panel

# Trading days. One Indian trading year is 247 sessions, as elsewhere.
MOMENTUM_SHORT = 21  # about a month
MOMENTUM_MID = 63  # about a quarter
MOMENTUM_LONG = 247  # about a year
MOMENTUM_SKIP = 21  # the latest month left out of the long window
VOLATILITY_WINDOW = 21

RELATIVE_FEATURES = ["mom_1m", "mom_3m", "mom_12_1", "vol_1m"]


def relative_signals(close: pd.DataFrame) -> dict:
    """
    Compute the signals from a wide close-price matrix.

    12-1 momentum is the return over the past year excluding the latest
    month - the standard construction, since over a single month stocks
    tend to reverse rather than continue, which would muddy the
    longer-horizon signal.

    :param close: (df) dates x tickers close prices, sorted by date
    :return: (dict) feature name -> dates x tickers frame
    """
    return {
        "mom_1m": close / close.shift(MOMENTUM_SHORT) - 1.0,
        "mom_3m": close / close.shift(MOMENTUM_MID) - 1.0,
        "mom_12_1": close.shift(MOMENTUM_SKIP) / close.shift(MOMENTUM_LONG)
        - 1.0,
        "vol_1m": close.pct_change().rolling(VOLATILITY_WINDOW).std(),
    }


def add_relative_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach the relative signals to a feature table.

    :param df: (df) feature table as load_features returns it
    :return: (df) the same rows and index, with RELATIVE_FEATURES added
    """
    tickers = sorted(df["tic"].unique())
    raw = align_calendar(build_panel(tickers), tickers)
    close = raw.pivot(index="date", columns="tic", values="close")
    signals = relative_signals(close.sort_index())

    keys = pd.MultiIndex.from_arrays([df["date"], df["tic"]])
    out = df.copy()
    for name, frame in signals.items():
        out[name] = frame.stack(future_stack=True).reindex(keys).to_numpy()

    missing = out[RELATIVE_FEATURES].isna().any(axis=1)
    if missing.any():
        first = out.loc[missing, "date"].min().date()
        raise ValueError(
            f"Relative features undefined on {int(missing.sum())} rows, "
            f"from {first}. The raw files in {data_config.RAW_DATA_DIR} "
            f"must reach at least {MOMENTUM_LONG} sessions before the "
            f"feature table starts."
        )
    return out
