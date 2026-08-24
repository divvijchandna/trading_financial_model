"""
Central configuration for the SENSEX data pipeline.

Trading universe, benchmark, date range and on-disk paths live here so
that the loader, preprocessor and downstream RL code all agree on one
source of truth.
"""

from pathlib import Path

# Repo root, derived from this file so paths work regardless of cwd.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data_pipeline" / "data" / "raw" / "yfinance"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data_pipeline" / "data" / "processed"

# Processed long-format feature table written by the preprocessor.
FEATURES_FILE = PROCESSED_DATA_DIR / "sensex_features.csv"

# ---------------------------------------------------------------------
# Trading universe
# ---------------------------------------------------------------------
# These are BSE SENSEX constituent *companies*, but priced off their NSE
# listing (".NS"). Yahoo's BSE feed (".BO") returns only a handful of
# recent rows for roughly two thirds of these names, while the NSE
# listing has complete history for every one of them. NSE and BSE prices
# for Indian large caps track within a few basis points due to
# arbitrage, so this does not materially change the research. The
# benchmark below is still the actual SENSEX index.
#
# SELECTION RULE: the universe is anchored to the SENSEX membership of
# the mid-2010s rather than to today's index, and is then held fixed for
# the whole backtest. Anchoring at the start of the sample rather than
# the end is what the paper does ("Dow 30 constituents at 01/01/2016")
# and is the main defence against survivorship bias: names that were
# later demoted out of the index are still traded here, so the future
# does not leak into the universe. The list is fixed rather than
# rebalanced so that the environment sees a constant number of stocks,
# which keeps the observation and action dimensions constant.
#
# KNOWN LIMITATION - SURVIVORSHIP BIAS: companies that were merged or
# delisted out of existence during the sample cannot be included at all,
# because yfinance retains no history for dead tickers. HDFC Ltd is the
# clearest casualty: a top-weight constituent until it merged into HDFC
# Bank in July 2023, "HDFC.NS" now returns nothing whatsoever. Since the
# companies that disappeared are exactly the ones whose inclusion would
# correct the bias, a free data feed cannot fully eliminate it. The
# paper sidestepped this by sourcing Compustat through WRDS, which
# retains delisted securities. Some survivorship bias therefore remains
# and should be stated plainly when reporting results.
#
# DATA NOTE: all 30 names below were verified to have 2877 daily bars
# over 2015-01-01 to 2026-08-21 with an identical trading calendar. The
# only missing values sit in the most recent bar, where OHLC has not yet
# settled for a few names, so the preprocessor should drop any date that
# is not complete across the whole universe.
SENSEX_CONSTITUENTS = {
    "ASIANPAINT.NS": "Asian Paints",
    "AXISBANK.NS": "Axis Bank",
    "BAJAJ-AUTO.NS": "Bajaj Auto",
    "BHEL.NS": "Bharat Heavy Electricals",
    "CIPLA.NS": "Cipla",
    "COALINDIA.NS": "Coal India",
    "DRREDDY.NS": "Dr. Reddy's Laboratories",
    "GAIL.NS": "GAIL (India)",
    "HDFCBANK.NS": "HDFC Bank",
    "HEROMOTOCO.NS": "Hero MotoCorp",
    "HINDALCO.NS": "Hindalco Industries",
    "ICICIBANK.NS": "ICICI Bank",
    "INFY.NS": "Infosys",
    "JSWSTEEL.NS": "JSW Steel",
    "KOTAKBANK.NS": "Kotak Mahindra Bank",
    "LT.NS": "Larsen & Toubro",
    "M&M.NS": "Mahindra & Mahindra",
    "MARUTI.NS": "Maruti Suzuki",
    "NESTLEIND.NS": "Nestle India",
    "NTPC.NS": "NTPC",
    "ONGC.NS": "ONGC",
    "POWERGRID.NS": "Power Grid Corporation",
    "SBIN.NS": "State Bank of India",
    "SUNPHARMA.NS": "Sun Pharmaceutical Industries",
    "TCS.NS": "Tata Consultancy Services",
    "TATAPOWER.NS": "Tata Power",
    "TATASTEEL.NS": "Tata Steel",
    "TITAN.NS": "Titan Company",
    "ULTRACEMCO.NS": "UltraTech Cement",
    "WIPRO.NS": "Wipro",
}

# 30 names, matching the portfolio size used in the paper.
SENSEX_TICKERS = list(SENSEX_CONSTITUENTS)

# The SENSEX index itself. This is NOT the baseline the agent is scored
# against - that is an equal-weight portfolio of the 30 stocks above,
# built in portfolio/baselines.py. The index makes a poor yardstick
# here because it is float-cap weighted and rebalances semi-annually,
# so comparing against it would mix up how well the agent trades with
# how the fixed 2015 universe happened to fare against an evolving
# index. Equal weight over the identical universe isolates the former.
#
# It is still downloaded, since it costs nothing and is useful context
# when writing up how the universe behaved relative to the wider market.
BENCHMARK_TICKER = "^BSESN"

# ---------------------------------------------------------------------
# Date range
# ---------------------------------------------------------------------
# Start early enough to cover several market regimes, including the
# COVID crash, which matters for the turbulence-index work later on.
START_DATE = "2015-01-01"

# End date is exclusive (yfinance convention).
#
# Pinned to a fixed date rather than date.today() so the dataset is
# reproducible. Two things make a live end date actively harmful here:
#
#   * yfinance retroactively rescales adjusted prices every time a
#     dividend or split goes ex, so a refetch rewrites years of history
#     rather than appending a row. One observed refresh changed 127,709
#     lines across the 31 raw files.
#   * Any figure quoted from a live dataset is tied to the day it was
#     run, and cannot be reproduced afterwards.
#
# Move this forward deliberately when you want newer data, and expect
# every metric to shift when you do.
END_DATE = "2026-08-22"

# Daily bars, matching the paper.
INTERVAL = "1d"

# ---------------------------------------------------------------------
# Technical indicators
# ---------------------------------------------------------------------
# The paper's state space carries MACD, RSI, CCI and ADX per stock. PPO
# stands in for MACD (see the deviation note below) and a moving-average
# cross is added on top, so the state vector here is
# [balance, prices, shares, ppo, rsi, cci, adx, ma_spread].
#
# DEVIATION FROM THE PAPER: the Percentage Price Oscillator is used in
# place of MACD. The two carry the same signal - both are fast EMA minus
# slow EMA - but MACD reports it in absolute currency units while PPO
# divides by the slow EMA to express it as a percentage:
#
#     PPO = (EMA_fast - EMA_slow) / EMA_slow * 100
#
# That matters here because this universe spans roughly 172 to 13,565
# rupees, which left raw MACD ranges differing by about 96x between the
# cheapest and priciest names. A network reading that state would be
# driven by price level rather than by signal strength. The paper's Dow
# constituents sat in a far narrower price band, so the issue barely
# arose there. PPO is scale-free and comparable across the whole
# universe.
#
# NAMING: "PPO" here is the indicator, not Proximal Policy Optimization.
# The RL agent of the same name is unrelated.
PPO_FAST = 12
PPO_SLOW = 26
PPO_SIGNAL = 9

# The reference implementation used 30-period windows ("rsi_30",
# "cci_30", "dx_30") rather than the more conventional 14 or 20, so 30
# is kept throughout for comparability with the paper's results.
RSI_WINDOW = 30
CCI_WINDOW = 30
ADX_WINDOW = 30

# ADDITION BEYOND THE PAPER: a moving-average cross, at the classic
# 50/200 "golden cross" windows. Every indicator above is short-horizon
# (12/26 EMAs, 30-bar windows), so none of them can tell the agent which
# side of a long-term trend the stock is on. This fills that gap.
#
# It is fed as a continuous, scale-free spread rather than as a discrete
# crossover event:
#
#     ma_spread = (SMA_fast - SMA_slow) / SMA_slow * 100
#
# The sign is the cross itself (positive is a golden cross, negative a
# death cross) while the magnitude says how far apart the averages have
# pulled, which is a measure of trend conviction. A bare +1/-1 flag would
# throw that magnitude away and give the network a step function to
# learn from; the sign is trivially recoverable from the spread anyway,
# so a separate flag would be redundant.
#
# Note this shares its functional form with PPO, differing in horizon
# (50/200 simple averages versus 12/26 exponential ones) - see the
# measured correlation between the two before treating it as wholly
# independent information.
MA_FAST_WINDOW = 50
MA_SLOW_WINDOW = 200

# Sessions of history required before the turbulence index is defined.
# The reference used 252; 247 keeps it at one Indian trading year, in
# line with every other window here. Turbulence needs enough history to
# estimate a 30x30 covariance, so this is the longest warm-up of
# anything in the pipeline apart from the slow moving average.
TURBULENCE_LOOKBACK = 247

# Longest lookback any indicator needs, used to drop the warm-up period
# where indicator values are not yet meaningful. The slow moving average
# is the binding constraint at 200 bars. ADX is next and needs roughly
# twice its own window: one pass to build the directional indicators, a
# second to smooth them into ADX. Measured first valid positions are
# SMA_slow 199, ADX 59, PPO 35, RSI 30, CCI 29.
#
# The 200-bar warm-up costs about ten months off the front of the
# sample. That is the price of the long-horizon signal; drop
# MA_SLOW_WINDOW to reclaim it.
#
# Raising any window above means revisiting this number. Getting it too
# low is caught by the validation in the preprocessor's drop_warmup
# rather than passing silently.
_WARMUPS = (
    PPO_SLOW + PPO_SIGNAL,
    RSI_WINDOW,
    CCI_WINDOW,
    2 * ADX_WINDOW,
    MA_SLOW_WINDOW,
    # Turbulence consumes one return per session, so it needs one more
    # session than its lookback before the first reading exists.
    TURBULENCE_LOOKBACK + 1,
)
INDICATOR_WARMUP = max(_WARMUPS)
