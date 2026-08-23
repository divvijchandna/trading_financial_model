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
