"""
Simulation constants shared by the portfolio baselines and the RL agent.

These live outside both packages on purpose. The agent and the baselines
it is measured against have to start with the same capital and pay the
same costs, or the comparison between them means nothing. Keeping one
definition removes the chance of the two drifting apart.

Values are calibrated to Indian equities rather than taken from the
paper unchanged; each deviation is explained below.

Named settings.py rather than config.py to keep project-wide simulation
economics visually distinct from the per-package config modules
(data_pipeline/config.py, rl/config.py), which cover how the dataset is
built and how the agent behaves respectively.
"""

# Starting capital for every strategy, in rupees. Ten crore, which is
# about $1.15M and so matches the paper's $1,000,000 in real economic
# scale rather than copying the figure 1,000,000 literally.
#
# Results barely depend on this number. Positions are held in rupees
# rather than whole shares, so returns are scale-invariant: multiplying
# capital by a hundred leaves every reported metric essentially
# unchanged. It is chosen for interpretability, not because the model
# needs a particular value.
#
# It used to be load-bearing, when the RL agent inherited the paper's
# fixed 100-share trade cap and capital had to be large enough for that
# cap to mean anything against 13,500-rupee shares. The agent now sizes
# trades as a fraction of portfolio value instead (see rl/config.py), so
# that coupling is gone and capital can be set freely.
INITIAL_CAPITAL = 100_000_000

# Charged on the value of each trade, buys and sells alike.
#
# DEVIATION FROM THE PAPER, which assumes 0.1%. Indian delivery equity
# costs slightly more once everything is counted:
#
#   buy  ~0.118%  STT 0.1% + stamp duty 0.015% + exchange/SEBI charges
#   sell ~0.103%  STT 0.1% + exchange/SEBI charges
#
# 0.12% covers both sides with a little room, and is deliberately on the
# conservative side of the true figure because this model ignores
# slippage and market impact entirely. That understatement matters most
# for high-turnover strategies, so erring high keeps the agent honest
# rather than flattering it against the passive baselines.
TRANSACTION_COST_PCT = 0.0012

# Sessions per year, used to annualise daily statistics.
#
# DEVIATION FROM THE PAPER, which uses the US convention of 252. Indian
# exchanges observe more holidays: full calendar years 2016-2025 in this
# dataset average 247.0 sessions, ranging from 243 to 251. Using 252
# would overstate annualised volatility by about 0.17 percentage points.
TRADING_DAYS_PER_YEAR = 247

# Annualised risk-free rate used in the Sharpe ratio.
#
# DEVIATION FROM THE PAPER, whose reference implementation used no
# risk-free adjustment at all. That is defensible for US data in the
# near-zero-rate 2009-2015 era but badly misleading here: Indian 10-year
# government paper yielded roughly 6-7.5% across this sample, so a zero
# rate credits every strategy with the entire risk-free return.
#
# The effect is large. At 0% the equal-weight quarterly baseline shows a
# Sharpe of 1.06; at 6.5% it is 0.67.
#
# Note this does NOT shift strategies uniformly. Sharpe moves with
# -1/sigma as the rate rises, so lower-volatility strategies are
# penalised more, and rankings can change. Do not assume a comparison
# made at one rate holds at another.
RISK_FREE_RATE = 0.065
