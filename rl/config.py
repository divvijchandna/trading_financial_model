"""
Configuration for the reinforcement learning trading environment.

Capital and cost assumptions are not repeated here - they come from the
project-level settings module, so the agent and the passive baselines it
is scored against cannot drift apart.

Further environment constants (reward scaling, episode handling) join
this file when the environment itself is written.
"""

import settings

# ---------------------------------------------------------------------
# Trade sizing
# ---------------------------------------------------------------------
# The largest single trade the agent may place in one stock on one day,
# as a fraction of the portfolio's CURRENT total value.
#
# Actions arrive in [-1, 1] per stock and are converted to a rupee
# amount before any share count is worked out:
#
#     trade_value  = action * MAX_TRADE_FRACTION * portfolio_value
#     shares       = trade_value / price
#
# DEVIATION FROM THE PAPER, which caps trades at a fixed 100 SHARES and
# scales the action by that share count directly. A share-count cap only
# behaves sensibly when every stock costs roughly the same, which held
# for the Dow constituents ($50-400) but fails badly here. Measured on
# this universe, a flat 100-share cap buys 17,200 rupees of GAIL but
# 13,56,500 rupees of Maruti - the same action number carrying 79x the
# economic exposure depending on which stock it lands on.
#
# It is unstable over time as well, because the spread tracks whatever
# the price dispersion happens to be: 226x in 2016, 192x in 2021, 99x in
# 2026. An agent trained under that cap has to learn a per-stock, per-era
# scaling factor implicitly before it can learn anything about trading,
# and the meaning of its own actions shifts under it as prices drift.
#
# Sizing by value removes both problems at once. One action value means
# one economic commitment, in every stock and every year.
#
# The fraction is set to reproduce the paper's proportions rather than
# invent new ones. There, 100 shares of a typical $150 Dow name is
# $15,000 against $1,000,000 of capital: 1.5% of the portfolio, or about
# 0.45x an equal-weight position across 30 names. 1.5% here gives the
# same 0.45x, so trade sizing stays comparable to the published setup
# even though the mechanism differs.
MAX_TRADE_FRACTION = 0.015

# Taking the fraction against current rather than initial portfolio
# value keeps trade sizing proportionate as the account compounds. Over
# this sample a passive baseline grows more than fourfold, so a cap
# pinned to the starting capital would shrink to under a third of its
# intended size by the end, quietly throttling the agent late in the
# backtest for no reason connected to the market.
SIZE_AGAINST_CURRENT_VALUE = True


def max_trade_value(portfolio_value: float) -> float:
    """
    Rupee ceiling on a single stock's trade for one step.

    :param portfolio_value: (float) current total portfolio value
    :return: (float) largest permitted trade value
    """
    base = portfolio_value
    if not SIZE_AGAINST_CURRENT_VALUE:
        base = settings.INITIAL_CAPITAL
    return MAX_TRADE_FRACTION * base


# ---------------------------------------------------------------------
# Action scheme
# ---------------------------------------------------------------------
# What an action means.
#
#   "trade" - the paper's scheme: each action is a trade, buying or
#             selling up to MAX_TRADE_FRACTION of the portfolio in that
#             stock today. Holdings are the sum of every trade so far.
#   "tilt"  - each action is a TARGET WEIGHT, expressed as a tilt around
#             equal weight:
#
#                 w_i = (1/N) * (1 + TILT_STRENGTH * a_i),  a_i in [-1, 1]
#
#             renormalised to sum to one. The episode opens fully
#             invested at 1/N, and each day the book is traded to the
#             target.
#
# Why the tilt: under "trade" nothing anchors the portfolio, and the
# agent drifted into concentrated bets (17.3% volatility against 1/N's
# 15.1% on the test phase). Under "tilt" a fresh policy - whose actions
# start near zero, as Stable-Baselines3 scales its output layer by 0.01
# - holds equal weight from day one, and no stock can leave the band
# [1 - k, 1 + k] x 1/N. Learning only has to find improvements on 1/N,
# and the worst case is bounded near it.
#
# The observation is deliberately left as it is, so a comparison
# against "trade" measures the action scheme alone.
ACTION_MODE = "trade"

# k in the formula above. 0.5 lets a stock range from half to one and a
# half times its equal weight. Too small and the agent cannot differ
# from 1/N; too large and concentration returns. Tuned on validate.
TILT_STRENGTH = 0.5

# Gaps between a stock's target and current value smaller than this
# fraction of the portfolio are not traded. Without it the small daily
# wobble in the policy's output would trade every stock every day, for
# nothing but costs. 0.25% of the book is 7.5% of a 1/N position.
TILT_NO_TRADE_BAND = 0.0025

# ---------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------
# What the agent sees.
#
#   "basic"    - the paper's state: cash, 30 raw prices, 30 share counts
#                and the five indicators per stock (211 numbers).
#   "relative" - cash as a share of the book, the 30 current weights,
#                and for each stock its cross-sectional RANK that day on
#                the five indicators plus four more signals (see
#                rl/features.py): 1- and 3-month momentum, 12-1 month
#                momentum, and 21-day volatility (301 numbers).
#
# Why: beating equal weight is a relative problem - which stocks to hold
# more of than others - but the basic state shows each stock alone. Its
# raw prices also trend upward for a decade, so late years lie outside
# anything seen in training, and share counts mean nothing without the
# price beside them. Weights and ranks say the same thing in any year.
# Momentum and low volatility are among the best-documented
# cross-sectional signals in equities (Jegadeesh and Titman 1993 on
# momentum; the low-volatility effect is the reason minimum variance
# works).
FEATURE_SET = "basic"

# Positions are held to fractional shares rather than whole ones. The
# passive baselines already allocate by rupee amount, so requiring whole
# shares of the agent alone would hand them an edge it could not match -
# especially on a 13,500-rupee share, where rounding is a real
# constraint. Both sides idealise execution equally this way.
ALLOW_FRACTIONAL_SHARES = True

# ---------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------
# How the agent is graded each step.
#
#   "absolute" - the paper's reward: the day's change in portfolio value.
#   "excess"   - that day's return MINUS the equal-weight return of the
#                same universe.
#
# DEVIATION FROM THE PAPER, and the reason for it: under the absolute
# reward, measured on a trained agent, 83% of the variance in its daily
# return is explained by the market. Only 16.6% comes from its own
# allocation decisions. It is therefore graded almost entirely on beta
# it would receive from any allocation whatsoever, and the signal that
# actually depends on its choices is buried six times over.
#
# Subtracting the equal-weight return removes the common market move, so
# essentially all of what remains is attributable to the decisions being
# learned. It also sets the agent the right problem: the benchmark it
# has to beat is 1/N, so 1/N is what it should be scored against.
#
# RESULT: tested and rejected. Five seeds each on the validate phase,
# gate on: absolute mean Sharpe 0.514 (se 0.060), excess 0.166 (se
# 0.048) - a gap more than twice the noise threshold. The likely reason
# is that an agent holding mostly cash in a handful of names cannot
# control its excess return well enough for the signal to be
# learnable. Absolute is the default again; excess stays available via
# --reward-mode for a retest once the action is a tilt around 1/N.
REWARD_MODE = "absolute"

# Absolute mode: the day's rupee change, scaled to order 1. Derived from
# capital rather than hardcoded, so it holds if the capital changes. A
# typical daily move is about 1% of the portfolio, so at ten crore this
# evaluates to 1e-6. The paper uses 1e-4 against $1,000,000.
REWARD_SCALING = 100.0 / settings.INITIAL_CAPITAL

# Excess mode: the reward is the excess return expressed in percentage
# points, so a day beating the benchmark by 40 basis points scores 0.4.
# Measured daily excess-return standard deviation is about 0.39%, which
# puts the reward in a range PPO handles comfortably without further
# tuning.
EXCESS_REWARD_SCALING = 100.0

# "risk" mode - a mean-variance reward: the day's portfolio return r,
# less a penalty on its square,
#
#     reward = (r - RISK_AVERSION * r^2) * RISK_REWARD_SCALING
#
# The agent is scored on Sharpe but, under "absolute", trained on return
# alone, so it is indifferent to how much risk earned that return. The
# penalty closes the gap: swings now cost reward, so steadier portfolios
# are preferred. Mean-variance utility is the textbook way to put risk
# into an objective; it is chosen here over the differential Sharpe
# ratio because it has no running estimates to warm up.
#
# Scale of the penalty: a typical day here has r around +0.05% on
# average and r^2 around 1.5e-4 (1.2% daily volatility), so at
# RISK_AVERSION = 3 the expected penalty, about 4.5e-4, is comparable
# to the expected return. 1 makes it mild, 10 dominant. Tuned on
# validate.
RISK_AVERSION = 3.0

# Return in percentage points, as for the excess reward, so a 1% day
# scores about 1.
RISK_REWARD_SCALING = 100.0

# ---------------------------------------------------------------------
# Train and trade windows
# ---------------------------------------------------------------------
# The sample is split into two phases, each a train window followed by a
# walk-forward trade window:
#
#   validate  train 2016-2018, trade 2019-2021
#   test      train 2016-2021, trade 2022 onward
#
# Every design decision - reward, features, action scheme,
# hyperparameters - is made by comparing runs on VALIDATE. The test
# window is traded once, at the end, with whatever configuration
# validation chose.
#
# The reason for keeping them apart: each time a test-period result is
# looked at and something is changed in response, the test period leaks
# into the design. After a dozen rounds of that, a good test score only
# shows the configuration was fitted to 2022-2026, not that it works.
# Runs made before this split existed (seed0-seed4) already traded the
# test window, which is one more reason to stop consulting it now.
#
# The validation window covers the 2020 crash, so it also exercises the
# turbulence gate - the test window contains no comparable event. The
# cost is a shorter initial training window, about 740 sessions against
# the test phase's 1,480; a configuration that only works with the
# longer history would be flagged late, on test, which is acceptable.
#
# The baselines are always re-scored over the same trade window as the
# agent, so either phase compares like with like.
PHASES = {
    "validate": {
        "train_end": "2018-12-31",
        "trade_start": "2019-01-01",
        "trade_end": "2021-12-31",
    },
    "test": {
        "train_end": "2021-12-31",
        "trade_start": "2022-01-01",
        "trade_end": None,  # to the end of the feature table
    },
}
DEFAULT_PHASE = "validate"

# The paper keeps training through the trading stage so the agent tracks
# changing market dynamics, retraining every quarter. That is only sound
# walk-forward: at each step the agent may train on data strictly before
# the window it is about to trade, never on the window itself. The
# training loop owns this; the environment simply receives whichever
# window it is given.
RETRAIN_EVERY = 63  # trading days, about one quarter

# ---------------------------------------------------------------------
# PPO hyperparameters
# ---------------------------------------------------------------------
# Following the reference where it was explicit. It used ent_coef=0.005
# and nminibatches=8, which against 2048 rollout steps is a 256 batch.
# The learning rate is Stable-Baselines3's default.
PPO_KWARGS = {
    "learning_rate": 3e-4,
    "n_steps": 2048,
    "batch_size": 256,
    "ent_coef": 0.005,
    "gamma": 0.99,
}

# Timesteps for the first fit, then for each quarterly refit. Refits are
# warm-started from the previous policy rather than trained from
# scratch, so learning accumulates instead of restarting each quarter.
#
# Sizing these needs the episode length in mind. The training window is
# about 1,480 days, so one episode is ~1,479 steps and PPO's 2,048-step
# rollout is barely more than one pass through it. An earlier setting of
# 100k initial and 20k per refit gave the initial fit 48 policy updates
# and each refit only NINE - far too few for a 211-dimensional
# observation and a 30-dimensional continuous action space, where
# standard benchmarks on much simpler problems use millions of steps.
#
# At the measured throughput of roughly 2,400 steps/sec these settings
# total about 2.3M steps, or some 16 minutes, which comfortably exceeds
# the reference implementation's 1.9M.
TIMESTEPS_INITIAL = 500_000
TIMESTEPS_RETRAIN = 100_000

# Fixed so a run can be reproduced.
SEED = 0

# ---------------------------------------------------------------------
# Observation scaling
# ---------------------------------------------------------------------
# The raw state mixes quantities spanning eight orders of magnitude: a
# balance near 1e8, prices near 1e3, holdings near 1e4, and indicators
# near 1e1. A network fed that directly is dominated by whichever input
# happens to be largest, and the paper's implementation had the same
# flaw. Stable-Baselines3's VecNormalize keeps running mean and variance
# per element and standardises against them.
#
# Statistics are updated only while training and frozen while trading,
# so no evaluation-period observation influences how earlier ones were
# scaled.
NORMALISE_OBSERVATIONS = True

# ---------------------------------------------------------------------
# Turbulence gate
# ---------------------------------------------------------------------
# The paper's risk control. When the turbulence index exceeds a
# threshold the agent stops buying and liquidates what it holds,
# resuming only once the market calms. This is what the paper credits
# for surviving March 2020 with a -9.7% drawdown against the index's
# -37.1%.
#
# It is a MECHANICAL OVERRIDE, not an observation. The policy never sees
# turbulence and cannot learn to anticipate it; the gate simply
# overrules whatever action was chosen. Feeding it to the network
# instead would be a different experiment - probably an interesting one,
# but it would no longer isolate the effect of the risk control.
#
# RESULT: switched off. Five seeds each on the validate phase: gate on
# mean Sharpe 0.51 (se 0.06), gate off 0.95 (se 0.17) - a gap of 0.43
# against a noise threshold of 0.35. Almost all of it is 2020. The gate
# sold into the crash and, with turbulence staying high for months,
# held the agent in cash through the rebound (2020 Sharpe -0.28 gated,
# 0.99 ungated); 2019 and 2021 barely differ. The same gate applied to
# the passive baselines cut their Sharpe too, so this is a property of
# the rule, not of the agent. Part of the damage is whipsaw: the 129
# flagged sessions form 69 separate halts, 48 of them a single day, and
# every halt is a full exit and re-entry - over 2,000% annual turnover
# for a gated baseline. The cost is drawdown: about -36% without the
# gate against -17% with it, level with fully invested 1/N.
TURBULENCE_GATE = False

# Quantile of TRAINING-period turbulence used as the threshold, as in
# the reference. Calibrating on the training window only matters: the
# 90th percentile of the full sample would be set partly by how
# turbulent the evaluation period turned out, which the agent cannot
# know at the time.
TURBULENCE_QUANTILE = 0.90

# Directories for saved policies and equity curves.
MODEL_DIR = "rl/trained_models"
RESULTS_DIR = "rl/results"
