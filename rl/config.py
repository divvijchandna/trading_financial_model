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


# Positions are held to fractional shares rather than whole ones. The
# passive baselines already allocate by rupee amount, so requiring whole
# shares of the agent alone would hand them an edge it could not match -
# especially on a 13,500-rupee share, where rounding is a real
# constraint. Both sides idealise execution equally this way.
ALLOW_FRACTIONAL_SHARES = True

# ---------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------
# The raw reward is the day's change in portfolio value, in rupees,
# which runs to six figures and would swamp PPO's value function. The
# paper scales by 1e-4 against $1,000,000 of capital, putting a typical
# daily move near 1.
#
# Derived from the capital rather than hardcoded, so the reward stays
# order-1 if the capital changes. A typical daily move is about 1% of
# the portfolio, so dividing by that lands in the same place: at ten
# crore this evaluates to 1e-6.
REWARD_SCALING = 100.0 / settings.INITIAL_CAPITAL

# ---------------------------------------------------------------------
# Train and trade windows
# ---------------------------------------------------------------------
# Roughly a 60/40 split of the usable sample. Training runs from the
# start of the feature table to the end of 2021; everything from 2022
# onward is held back for evaluation.
#
# The baselines must be re-scored over this same trade window before
# they are compared against the agent. Scoring them over the full
# sample while the agent only trades the tail would compare two
# different market periods and say nothing about skill.
TRAIN_END = "2021-12-31"
TRADE_START = "2022-01-01"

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
# scratch, which is what "continue training while trading" should mean,
# and is far cheaper: eighteen quarters at the initial budget would be
# most of two million steps.
TIMESTEPS_INITIAL = 100_000
TIMESTEPS_RETRAIN = 20_000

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
TURBULENCE_GATE = True

# Quantile of TRAINING-period turbulence used as the threshold, as in
# the reference. Calibrating on the training window only matters: the
# 90th percentile of the full sample would be set partly by how
# turbulent the evaluation period turned out, which the agent cannot
# know at the time.
TURBULENCE_QUANTILE = 0.90

# Directories for saved policies and equity curves.
MODEL_DIR = "rl/trained_models"
RESULTS_DIR = "rl/results"
