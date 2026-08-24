"""
Tests for data import and processing.

These cover the path from raw per-ticker CSVs through to the feature
table the environment will consume. The failures worth guarding against
here are the quiet ones: data that still looks perfectly reasonable
while being wrong, such as an indicator computed across two companies'
prices, or a warm-up value that is fabricated rather than missing.

Run the suite from the repo root:

    pytest
    pytest -v                 name every test
    pytest -k warmup          only tests matching "warmup"
    pytest -m realdata        only tests needing the real feature table
"""

import numpy as np
import pandas as pd
import pytest

from data_pipeline import config
from data_pipeline.modules.preprocessor import (
    FEATURE_COLUMNS,
    INDICATORS,
    TURBULENCE,
    add_turbulence,
    add_indicators,
    align_calendar,
    build_panel,
    drop_warmup,
    finalise,
    load_raw,
)

OHLC = ["open", "high", "low", "close"]


# ---------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------


def test_load_raw_reads_a_saved_csv(tmp_path, monkeypatch):
    """
    A raw CSV round-trips into the expected shape.

    tmp_path is a pytest-provided empty directory unique to this test,
    and monkeypatch redirects the configured data directory at it, so
    nothing touches the real dataset.
    """
    monkeypatch.setattr(config, "RAW_DATA_DIR", tmp_path)

    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2020-01-01 00:00:00+05:30", "2020-01-02 00:00:00+05:30"],
                utc=True,
            ).tz_convert("Asia/Kolkata"),
            "open": [1.0, 2.0],
            "high": [1.5, 2.5],
            "low": [0.5, 1.5],
            "close": [1.2, 2.2],
            "volume": [100, 200],
        }
    )
    frame.to_csv(tmp_path / f"TEST.NS_{config.INTERVAL}.csv", index=False)

    out = load_raw("TEST.NS")

    assert list(out.columns) == ["date", "tic"] + OHLC + ["volume"]
    assert (out["tic"] == "TEST.NS").all()
    assert len(out) == 2
    # The timezone and intraday component are stripped: these are daily
    # bars, so only the calendar date identifies an observation.
    assert out["date"].dt.tz is None
    assert out["date"].iloc[0] == pd.Timestamp("2020-01-01")


def test_load_raw_explains_a_missing_file(tmp_path, monkeypatch):
    """A missing download fails with instructions, not a bare traceback."""
    monkeypatch.setattr(config, "RAW_DATA_DIR", tmp_path)

    with pytest.raises(FileNotFoundError, match="data_pipeline.main"):
        load_raw("ABSENT.NS")


def test_index_ticker_strips_the_caret(tmp_path, monkeypatch):
    """
    The benchmark's "^" is dropped when naming its file.

    "^BSESN" cannot be written to disk verbatim on every platform, so
    the loader strips it. The reader has to strip it the same way or the
    benchmark silently goes missing.
    """
    monkeypatch.setattr(config, "RAW_DATA_DIR", tmp_path)

    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2020-01-01"]),
            "open": [1.0],
            "high": [1.0],
            "low": [1.0],
            "close": [1.0],
            "volume": [1],
        }
    )
    frame.to_csv(tmp_path / f"BSESN_{config.INTERVAL}.csv", index=False)

    assert len(load_raw("^BSESN")) == 1


def test_build_panel_stacks_every_ticker(tmp_path, monkeypatch, make_panel):
    """Stacking N tickers of D days yields N*D rows."""
    monkeypatch.setattr(config, "RAW_DATA_DIR", tmp_path)

    names = ["AAA.NS", "BBB.NS"]
    for tic in names:
        sub = make_panel(n_days=10, tickers=[tic])
        sub = sub.rename(columns={"date": "timestamp"})
        sub[["timestamp"] + OHLC + ["volume"]].to_csv(
            tmp_path / f"{tic}_{config.INTERVAL}.csv", index=False
        )

    out = build_panel(names)

    assert len(out) == 20
    assert set(out["tic"]) == set(names)


# ---------------------------------------------------------------------
# Calendar alignment
# ---------------------------------------------------------------------


def test_complete_data_keeps_every_date(panel, tickers):
    """Nothing is dropped when all tickers report on all dates."""
    out = align_calendar(panel, tickers)

    assert out["date"].nunique() == panel["date"].nunique()
    assert len(out) == len(panel)


def test_a_null_price_drops_the_whole_date(panel, tickers):
    """
    One ticker's missing bar removes that date for everyone.

    Trading a day when some prices are unknown is incoherent, so the
    date goes rather than being filled. This is the situation the real
    feed produces when a session has not settled yet.
    """
    victim = sorted(panel["date"].unique())[100]
    mask = (panel["tic"] == tickers[0]) & (panel["date"] == victim)
    panel.loc[mask, "close"] = np.nan

    out = align_calendar(panel, tickers)

    assert victim not in set(out["date"])
    assert out["date"].nunique() == panel["date"].nunique() - 1


def test_a_missing_row_drops_the_whole_date(panel, tickers):
    """A date is dropped when a ticker has no row at all for it."""
    victim = sorted(panel["date"].unique())[50]
    mask = (panel["tic"] == tickers[1]) & (panel["date"] == victim)
    trimmed = panel[~mask]

    out = align_calendar(trimmed, tickers)

    assert victim not in set(out["date"])


def test_alignment_leaves_a_rectangular_panel(panel, tickers):
    """Every surviving date carries a row for every ticker."""
    for i, tic in enumerate(tickers[:2]):
        victim = sorted(panel["date"].unique())[10 * (i + 1)]
        mask = (panel["tic"] == tic) & (panel["date"] == victim)
        panel.loc[mask, "high"] = np.nan

    out = align_calendar(panel, tickers)
    counts = out.groupby("date").size()

    assert (counts == len(tickers)).all()
    assert len(out) == out["date"].nunique() * len(tickers)


# ---------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------


def test_all_indicator_columns_are_added(panel):
    """Every column the state space expects appears."""
    out = add_indicators(panel)

    for name in INDICATORS:
        assert name in out.columns


def test_indicators_do_not_bleed_between_tickers(panel, tickers):
    """
    Each ticker's indicators depend only on its own prices.

    Computing across the stacked frame instead of per ticker would blend
    one company's history into another's - and the output would still
    look like a plausible indicator, so nothing else would catch it.
    """
    baseline = add_indicators(panel).set_index(["tic", "date"])

    tampered = panel.copy()
    mask = tampered["tic"] == tickers[0]
    tampered.loc[mask, ["open", "high", "low", "close"]] *= 1.5
    after = add_indicators(tampered).set_index(["tic", "date"])

    for other in tickers[1:]:
        pd.testing.assert_frame_equal(
            baseline.loc[other, INDICATORS],
            after.loc[other, INDICATORS],
        )


def test_bounded_indicators_stay_in_range(panel):
    """RSI and ADX are bounded to [0, 100] by construction."""
    out = add_indicators(panel).dropna(subset=INDICATORS)

    for name in ("rsi", "adx"):
        assert out[name].between(0.0, 100.0).all()


def test_indicators_are_scale_free(panel, tickers):
    """
    Doubling a stock's price must not change its indicators.

    This is why PPO replaced MACD: MACD is quoted in currency units, so
    an expensive stock produced far larger values than a cheap one and
    the network would key on price level rather than on signal. All four
    indicators here are ratios or bounded ranges, so they are invariant.
    """
    baseline = add_indicators(panel).set_index(["tic", "date"])

    scaled = panel.copy()
    mask = scaled["tic"] == tickers[0]
    scaled.loc[mask, ["open", "high", "low", "close"]] *= 2.0
    after = add_indicators(scaled).set_index(["tic", "date"])

    pd.testing.assert_frame_equal(
        baseline.loc[tickers[0], INDICATORS],
        after.loc[tickers[0], INDICATORS],
    )


# ---------------------------------------------------------------------
# Turbulence
# ---------------------------------------------------------------------


def test_turbulence_is_one_value_per_date(panel, tickers):
    """
    Turbulence is market-wide, so every ticker shares the day's reading.

    It is not a per-stock feature, and treating it as one would be a
    category error - the gate is a statement about the market, not about
    any individual holding.
    """
    out = add_turbulence(add_indicators(align_calendar(panel, tickers)))

    per_date = out.groupby("date")[TURBULENCE].nunique(dropna=False)
    assert (per_date == 1).all()


def test_turbulence_is_never_negative(panel, tickers):
    """
    A Mahalanobis distance cannot be negative.

    A negative reading would mean the covariance estimate was not
    positive definite, which would make the whole index meaningless.
    """
    out = add_turbulence(add_indicators(align_calendar(panel, tickers)))
    defined = out[TURBULENCE].dropna()

    assert len(defined) > 0
    assert (defined >= 0).all()


def test_turbulence_stays_out_of_the_observation(panel, tickers):
    """
    Turbulence must not reach the agent as a feature.

    It drives a mechanical halt instead. If it crept into INDICATORS the
    policy would start observing it, which is a different experiment
    from the paper's, and the observation dimension would change
    underneath any already-trained model.
    """
    assert TURBULENCE not in INDICATORS
    assert TURBULENCE in FEATURE_COLUMNS


def test_turbulence_matches_a_hand_calculation(panel, tickers, monkeypatch):
    """
    The index equals the Mahalanobis distance, computed independently.

    Pins the formula rather than just its shape, and specifically pins
    which observations go into the estimate: the mean and covariance must
    come from days STRICTLY BEFORE the one being scored. Folding the
    day's own return into them is a subtle self-reference that dampens
    exactly the outliers the gate exists to detect - and it survives a
    future-corruption test, because it leaks sideways rather than
    backwards.
    """
    lookback = 60
    monkeypatch.setattr(config, "TURBULENCE_LOOKBACK", lookback)

    aligned = align_calendar(panel, tickers)
    out = add_turbulence(add_indicators(aligned))

    prices = aligned.pivot(index="date", columns="tic", values="close")
    prices = prices.sort_index()
    returns = prices.pct_change().dropna()

    got = out.drop_duplicates("date").set_index("date")[TURBULENCE]

    # Check several dates, including the very first defined one.
    for i in (lookback, lookback + 1, lookback + 25):
        history = returns.iloc[:i]
        today = returns.iloc[i].to_numpy()
        deviation = today - history.mean().to_numpy()
        expected = float(
            deviation @ np.linalg.solve(history.cov().to_numpy(), deviation)
        )

        when = prices.index[i + 1]
        assert got.loc[when] == pytest.approx(expected, rel=1e-9)


def test_turbulence_does_not_look_ahead(panel, tickers, monkeypatch):
    """
    A date's reading depends only on prices up to that date.

    Corrupting the tail of the panel must leave earlier readings
    untouched. This is the property the whole risk control rests on: a
    gate informed by future prices would "protect" the agent from
    crashes it could not have seen coming, and would look spectacular in
    a backtest while being worthless live.
    """
    # A shorter lookback than production uses, so the 400-day synthetic
    # panel has defined readings on both sides of the cutoff.
    monkeypatch.setattr(config, "TURBULENCE_LOOKBACK", 60)

    aligned = add_indicators(align_calendar(panel, tickers))
    baseline = add_turbulence(aligned).drop_duplicates("date")
    baseline = baseline.set_index("date")[TURBULENCE]

    cutoff = baseline.index[len(baseline) // 2]
    tampered = aligned.copy()
    mask = tampered["date"] > cutoff
    tampered.loc[mask, ["open", "high", "low", "close"]] *= 4.0

    after = add_turbulence(tampered).drop_duplicates("date")
    after = after.set_index("date")[TURBULENCE]

    before_cut = baseline.loc[baseline.index <= cutoff].dropna()
    assert len(before_cut) > 0
    pd.testing.assert_series_equal(
        before_cut, after.loc[before_cut.index], check_names=False
    )


# ---------------------------------------------------------------------
# Warm-up
# ---------------------------------------------------------------------


def test_warmup_removes_the_configured_number_of_dates(panel, tickers):
    """Exactly INDICATOR_WARMUP dates come off the front."""
    featured = add_turbulence(add_indicators(align_calendar(panel, tickers)))
    before = featured["date"].nunique()

    out = drop_warmup(featured)

    assert out["date"].nunique() == before - config.INDICATOR_WARMUP


def test_no_undefined_indicators_survive_warmup(panel, tickers):
    """Nothing null remains once the warm-up window is gone."""
    out = drop_warmup(
        add_turbulence(add_indicators(align_calendar(panel, tickers)))
    )

    assert not out[FEATURE_COLUMNS].isna().any().any()


def test_short_warmup_is_rejected(panel, tickers, monkeypatch):
    """
    Trimming too little must raise rather than pass silently.

    ADX is the trap: ta reports a literal 0.0 throughout its warm-up
    instead of NaN, so a null check alone would wave through dozens of
    fabricated readings telling the agent a stock has no trend.
    """
    featured = add_turbulence(add_indicators(align_calendar(panel, tickers)))
    monkeypatch.setattr(config, "INDICATOR_WARMUP", 10)

    with pytest.raises(ValueError, match="INDICATOR_WARMUP"):
        drop_warmup(featured)


def test_adx_zero_guard_fires_when_adx_is_binding(panel, tickers, monkeypatch):
    """
    The ADX-zero check works when it is the constraint that matters.

    With the shipped settings this guard never fires, because the
    200-bar moving average leaves nulls until index 199 while ADX has
    finished by 59 - so the null check always trips first and the ADX
    branch is unreachable. Shortening the moving average makes ADX
    binding again, which is the situation this guard exists for.

    Without this test the guard is dead code: deleting it entirely
    leaves the rest of the suite green.
    """
    monkeypatch.setattr(config, "MA_FAST_WINDOW", 5)
    monkeypatch.setattr(config, "MA_SLOW_WINDOW", 20)
    # Turbulence normally needs a year of history, which would make it
    # the binding constraint instead and trip the null check first.
    monkeypatch.setattr(config, "TURBULENCE_LOOKBACK", 20)
    featured = add_turbulence(add_indicators(align_calendar(panel, tickers)))

    # 40 clears every null (the slowest is PPO at ~35) but leaves ADX
    # still emitting zeros, which run to 59.
    monkeypatch.setattr(config, "INDICATOR_WARMUP", 40)

    with pytest.raises(ValueError, match="ADX"):
        drop_warmup(featured)


def test_configured_warmup_covers_every_indicator(panel, tickers):
    """
    The configured warm-up is long enough for the slowest indicator.

    Guards the constant itself: adding a longer-window indicator without
    raising INDICATOR_WARMUP would otherwise be caught only by chance.
    """
    out = drop_warmup(
        add_turbulence(add_indicators(align_calendar(panel, tickers)))
    )

    assert not out[FEATURE_COLUMNS].isna().any().any()
    assert not (out["adx"] == 0).any()
    assert config.INDICATOR_WARMUP >= 2 * config.ADX_WINDOW
    assert config.INDICATOR_WARMUP >= config.MA_SLOW_WINDOW


# ---------------------------------------------------------------------
# Final shape
# ---------------------------------------------------------------------


def test_finalise_indexes_by_trading_day(panel, tickers):
    """
    The index becomes the day number, shared across that day's rows.

    The environment pulls a whole cross-section with df.loc[day], so
    this index is a load-bearing part of the contract, not a detail.
    """
    out = finalise(
        add_turbulence(add_indicators(align_calendar(panel, tickers)))
    )

    assert out.index.min() == 0
    assert out.index.max() == out["date"].nunique() - 1

    day0 = out.loc[0]
    assert len(day0) == len(tickers)
    assert day0["date"].nunique() == 1


def test_finalise_sorts_by_date_then_ticker(panel, tickers):
    """Ordering is deterministic, so positions map to the same stock."""
    out = finalise(
        add_turbulence(add_indicators(align_calendar(panel, tickers)))
    )

    assert out["date"].is_monotonic_increasing
    for day in (0, 5, out.index.max()):
        names = list(out.loc[day, "tic"])
        assert names == sorted(names)


# ---------------------------------------------------------------------
# The real dataset
# ---------------------------------------------------------------------


@pytest.mark.realdata
def test_real_panel_is_complete(real_features):
    """The processed file has no gaps and no nulls."""
    dates = real_features["date"].nunique()
    tics = real_features["tic"].nunique()

    assert not real_features.isna().any().any()
    assert len(real_features) == dates * tics


@pytest.mark.realdata
def test_real_universe_matches_config(real_features):
    """The file holds exactly the configured universe."""
    assert set(real_features["tic"]) == set(config.SENSEX_TICKERS)


@pytest.mark.realdata
def test_real_indicators_are_usable(real_features):
    """Bounded indicators are in range and ADX is never left unset."""
    assert real_features["rsi"].between(0.0, 100.0).all()
    assert real_features["adx"].between(0.0, 100.0).all()
    assert not (real_features["adx"] == 0).any()


@pytest.mark.realdata
def test_real_prices_are_coherent(real_features):
    """Prices are positive and the daily range is the right way round."""
    assert (real_features[OHLC] > 0).all().all()
    assert (real_features["high"] >= real_features["low"]).all()
    assert (real_features["high"] >= real_features["close"]).all()
    assert (real_features["low"] <= real_features["close"]).all()


@pytest.mark.realdata
def test_trading_calendar_comes_from_the_data(real_features):
    """
    The calendar is observed, never assumed.

    Indian sessions cannot be derived from a weekday rule. Holi, Diwali
    and Eid move every year, and the exchanges hold occasional weekend
    sessions - Diwali Muhurat trading and Budget day among them. This
    dataset contains three such weekend sessions, and a Mon-Fri calendar
    over the same span would invent around 150 holidays that traded.
    Reading the dates out of the data handles all of it with no holiday
    table to maintain.
    """
    dates = pd.DatetimeIndex(sorted(real_features["date"].unique()))

    weekend = dates[dates.dayofweek >= 5]
    assert len(weekend) > 0, "expected genuine weekend sessions"

    naive = pd.bdate_range(dates[0], dates[-1])
    assert (
        len(naive.difference(dates)) > 100
    ), "a weekday calendar should differ substantially from reality"

    # Sessions per year should sit near the Indian norm rather than the
    # 252 the US convention assumes.
    per_year = pd.Series(dates).dt.year.value_counts()
    full_years = per_year.drop([dates[0].year, dates[-1].year])
    assert full_years.between(235, 255).all()
