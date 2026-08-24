"""
Turns the raw per-ticker CSVs into one model-ready feature table.

Reads what main.py downloaded, stacks it into a long-format panel
(one row per date per ticker), keeps only the dates on which every
ticker has a complete bar, and attaches PPO, RSI, CCI and ADX per
ticker.

Run from the repo root, after main.py:

    python -m data_pipeline.modules.preprocessor

The output is sorted by (date, tic) and re-indexed so that all rows for
a single trading day share one integer index. That lets the RL
environment pull a whole day's cross-section with df.loc[day], which is
the access pattern the paper's implementation uses.
"""

import sys

import numpy as np
import pandas as pd
from ta.momentum import PercentagePriceOscillator, RSIIndicator
from ta.trend import ADXIndicator, CCIIndicator, SMAIndicator

from data_pipeline import config

OHLC = ["open", "high", "low", "close"]

# Indicator columns added by add_indicators, in state-vector order.
# These, and only these, form the agent's observation.
INDICATORS = ["ppo", "rsi", "cci", "adx", "ma_spread"]

# The turbulence index is deliberately NOT an indicator. It is a single
# market-wide number per date rather than a per-stock feature, and it
# drives a mechanical trading halt rather than being something the
# policy observes and reasons about. Keeping it out of INDICATORS is
# what stops it leaking into the observation vector.
TURBULENCE = "turbulence"

# Everything that must be defined before a date is tradeable.
FEATURE_COLUMNS = INDICATORS + [TURBULENCE]


def load_raw(ticker: str) -> pd.DataFrame:
    """
    Read one ticker's raw CSV.

    :param ticker: (str) yfinance symbol, e.g. "INFY.NS"
    :return: (df) pandas dataframe with a tic column attached
    """
    safe = ticker.replace("^", "").replace("/", "_")
    path = config.RAW_DATA_DIR / f"{safe}_{config.INTERVAL}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing raw data for {ticker} at {path}. "
            f"Run 'python data_pipeline/main.py' first."
        )

    df = pd.read_csv(path, parse_dates=["timestamp"])
    # Drop the intraday time and timezone: these are daily bars, so the
    # calendar date is the only part that identifies the observation,
    # and a plain date joins cleanly across tickers.
    df["date"] = df["timestamp"].dt.tz_localize(None).dt.normalize()
    df["tic"] = ticker
    return df[["date", "tic"] + OHLC + ["volume"]]


def build_panel(tickers: list) -> pd.DataFrame:
    """
    Stack every ticker's rows into one long-format panel.

    :param tickers: (list) symbols to include
    :return: (df) pandas dataframe of all rows, unaligned
    """
    return pd.concat([load_raw(t) for t in tickers], ignore_index=True)


def align_calendar(df: pd.DataFrame, tickers: list) -> pd.DataFrame:
    """
    Keep only dates where every ticker has a complete bar.

    Tickers can disagree on the trading calendar (suspensions, listing
    quirks) and the most recent bar is often still unsettled for a few
    names. Trading a day when some prices are unknown would be
    incoherent, so such dates are dropped outright rather than filled.

    :param df: (df) pandas dataframe, long-format panel
    :param tickers: (list) symbols that must all be present per date
    :return: (df) pandas dataframe covering complete dates only
    """
    complete = df.dropna(subset=OHLC)

    counts = complete.groupby("date")["tic"].nunique()
    full_dates = counts[counts == len(tickers)].index

    dropped = df["date"].nunique() - len(full_dates)
    if dropped:
        missing = sorted(set(df["date"].unique()) - set(full_dates))
        shown = [str(d.date()) for d in missing[:5]]
        suffix = " ..." if len(missing) > 5 else ""
        print(f"  dropped {dropped} incomplete date(s): {shown}{suffix}")

    return complete[complete["date"].isin(full_dates)].copy()


def _sma(close: pd.Series, window: int) -> pd.Series:
    """
    Simple moving average of the close price.

    :param close: (series) close prices for a single ticker
    :param window: (int) lookback in bars
    :return: (series) the moving average
    """
    return SMAIndicator(close=close, window=window).sma_indicator()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach the state-space indicators, per ticker.

    PPO, RSI and the moving-average spread read the close price; CCI and
    ADX also need the high and low. Indicators are calculated within each
    ticker's own series, so values never bleed across symbols.

    All are scale-free by construction - PPO and ma_spread are
    percentages, RSI and ADX are bounded to [0, 100], and CCI divides by
    its own mean deviation - so they stay comparable across a universe
    whose prices differ by two orders of magnitude.

    :param df: (df) pandas dataframe, calendar-aligned panel
    :return: (df) pandas dataframe with the INDICATORS columns added
    """
    out = []
    for tic, group in df.groupby("tic", sort=False):
        group = group.sort_values("date").copy()
        close, high, low = group["close"], group["high"], group["low"]

        group["ppo"] = PercentagePriceOscillator(
            close=close,
            window_slow=config.PPO_SLOW,
            window_fast=config.PPO_FAST,
            window_sign=config.PPO_SIGNAL,
        ).ppo()
        rsi = RSIIndicator(close=close, window=config.RSI_WINDOW)
        group["rsi"] = rsi.rsi()
        group["cci"] = CCIIndicator(
            high=high, low=low, close=close, window=config.CCI_WINDOW
        ).cci()
        group["adx"] = ADXIndicator(
            high=high, low=low, close=close, window=config.ADX_WINDOW
        ).adx()

        # Moving-average cross, expressed as the gap between the fast and
        # slow averages as a percentage of the slow one. Sign gives the
        # cross direction, magnitude gives trend conviction.
        fast = _sma(close, config.MA_FAST_WINDOW)
        slow = _sma(close, config.MA_SLOW_WINDOW)
        group["ma_spread"] = (fast - slow) / slow * 100

        out.append(group)

    return pd.concat(out, ignore_index=True)


def add_turbulence(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach the financial turbulence index, one value per date.

    Turbulence is the Mahalanobis distance of the day's cross-sectional
    returns from their historical distribution:

        turbulence = (y - mu) . inv(Sigma) . (y - mu)

    where y is today's return vector, and mu and Sigma are the mean and
    covariance of returns up to but NOT including today. A high reading
    means the market moved in a way that is unusual given how these
    stocks have historically co-moved - which is a different thing from
    simply moving a long way, since a large move that respects the usual
    correlations is not turbulent.

    The estimate expands: every date uses all prior history, matching
    the reference implementation. A rolling window reacts faster but is
    noisier. Either way it looks strictly backwards, so no date's
    reading is informed by its own future.

    The value is repeated across the date's rows so it travels with the
    panel. It is one number for the whole market, not per stock.

    :param df: (df) pandas dataframe with indicators attached
    :return: (df) pandas dataframe with a turbulence column
    """
    prices = df.pivot(index="date", columns="tic", values="close")
    prices = prices.sort_index()
    returns = prices.pct_change().dropna()

    dates = returns.index
    lookback = config.TURBULENCE_LOOKBACK
    values = pd.Series(np.nan, index=prices.index, name=TURBULENCE)

    # The BLAS matmul underneath cov() raises spurious divide-by-zero and
    # overflow flags on this platform for clean input; verified harmless.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for i in range(lookback, len(dates)):
            history = returns.iloc[:i]
            today = returns.iloc[i].to_numpy()

            deviation = today - history.mean().to_numpy()
            cov = history.cov().to_numpy()

            try:
                # solve rather than an explicit inverse: same answer,
                # better conditioned.
                values.iloc[i + 1] = float(
                    deviation @ np.linalg.solve(cov, deviation)
                )
            except np.linalg.LinAlgError:
                # A singular covariance would mean two stocks moved
                # identically for the whole history. Leave it undefined
                # rather than inventing a reading.
                continue

    out = df.merge(values.rename(TURBULENCE), left_on="date", right_index=True)
    return out.sort_values(["date", "tic"], ignore_index=True)


def drop_warmup(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove the leading dates where indicators are not yet defined.

    The reference implementation back-filled these instead, which quietly
    copies a future indicator value backwards into the warm-up window and
    leaks information the agent could not have had at the time. Dropping
    the affected dates costs a few weeks of an eleven-year sample and
    keeps the panel honest.

    Two different failure modes are checked, because the indicators do
    not agree on how they signal "not ready yet". PPO, RSI and CCI emit
    NaN, but ta's ADX emits a literal 0.0 for its whole warm-up, which
    would otherwise pass every null check while telling the agent the
    stock has no trend. Any indicator added later must be checked the
    same way rather than assumed to produce NaN.

    :param df: (df) pandas dataframe with indicator columns
    :return: (df) pandas dataframe with the warm-up period removed
    """
    warmup = config.INDICATOR_WARMUP
    tradeable = sorted(df["date"].unique())[warmup:]
    trimmed = df[df["date"].isin(tradeable)].copy()

    still_nan = int(trimmed[FEATURE_COLUMNS].isna().sum().sum())
    if still_nan:
        raise ValueError(
            f"{still_nan} undefined indicator values remain after "
            f"dropping {config.INDICATOR_WARMUP} warm-up dates. "
            f"Increase INDICATOR_WARMUP in config."
        )

    unset_adx = int((trimmed["adx"] == 0).sum())
    if unset_adx:
        raise ValueError(
            f"{unset_adx} ADX values are still exactly 0 after dropping "
            f"{config.INDICATOR_WARMUP} warm-up dates, which means the "
            f"ADX warm-up has not fully cleared. Increase "
            f"INDICATOR_WARMUP in config."
        )

    print(
        f"  dropped {config.INDICATOR_WARMUP} warm-up dates "
        f"({len(tradeable)} tradeable dates remain)"
    )
    return trimmed


def finalise(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sort and index the panel the way the environment expects.

    :param df: (df) pandas dataframe, fully featured panel
    :return: (df) pandas dataframe indexed by trading-day number
    """
    df = df.sort_values(["date", "tic"], ignore_index=True)
    # One integer per trading day, shared by every ticker on that day,
    # so env code can select a full cross-section with df.loc[day].
    df.index = df["date"].factorize()[0]
    return df


def load_features() -> pd.DataFrame:
    """
    Read the processed feature table back with its day index rebuilt.

    The trading-day index is derived from the date column rather than
    stored, so it has to be reapplied after loading. Downstream code
    should come through here rather than calling read_csv directly: a
    panel read without the index still looks perfectly valid but silently
    breaks the df.loc[day] cross-section lookup the environment depends
    on.

    :return: (df) pandas dataframe indexed by trading-day number
    """
    if not config.FEATURES_FILE.exists():
        raise FileNotFoundError(
            f"No feature table at {config.FEATURES_FILE}. Run "
            f"'python data_pipeline/modules/preprocessor.py' first."
        )

    df = pd.read_csv(config.FEATURES_FILE, parse_dates=["date"])
    return finalise(df)


def preprocess(save: bool = True) -> pd.DataFrame:
    """
    Run the full raw -> features pipeline.

    :param save: (bool) whether to write the result to disk
    :return: (df) pandas dataframe, the processed feature table
    """
    tickers = config.SENSEX_TICKERS

    print(f"Building panel for {len(tickers)} tickers")
    panel = build_panel(tickers)
    print(f"  {len(panel)} raw rows across {panel['date'].nunique()} dates")

    panel = align_calendar(panel, tickers)
    panel = add_indicators(panel)
    panel = add_turbulence(panel)
    panel = drop_warmup(panel)
    panel = finalise(panel)

    if save:
        config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        panel.to_csv(config.FEATURES_FILE, index=False)
        print(f"\nSaved {len(panel)} rows -> {config.FEATURES_FILE}")

    return panel


def main() -> int:
    panel = preprocess()

    dates = panel["date"].nunique()
    tics = panel["tic"].nunique()
    first, last = panel["date"].min().date(), panel["date"].max().date()
    print(f"\n{dates} trading days x {tics} tickers")
    print(f"Range: {first} -> {last}")

    nans = int(panel.isna().sum().sum())
    if nans or len(panel) != dates * tics:
        print(
            f"PROBLEM: {nans} NaN cells, "
            f"{len(panel)} rows vs {dates * tics} expected"
        )
        return 1

    print("Panel is complete and rectangular.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
