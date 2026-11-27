"""
Gymnasium trading environment for the SENSEX universe.

Models the paper's MDP: the agent observes balance, prices, holdings and
technical indicators, emits one continuous action per stock, and is
rewarded by the change in portfolio value net of costs.

Two deliberate departures from the reference implementation:

Actions are sized by VALUE, not by share count. The reference scales an
action by a fixed 100-share cap, which only behaves sensibly when every
stock costs about the same. Across this universe a flat share cap gives
the same action number wildly different economic weight - 17,200 rupees
of GAIL against 13,56,500 of Maruti. Sizing by rupee amount makes one
action mean one commitment everywhere. See rl/config.py.

The observation space admits negative values. The reference declares
low=0 while feeding in MACD and CCI, both of which go negative, so its
own observations fell outside the space it advertised.

Built for Gymnasium's current API: reset returns (obs, info) and step
returns (obs, reward, terminated, truncated, info).
"""

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

import settings
from data_pipeline.modules.preprocessor import INDICATORS, TURBULENCE
from rl import config as rl_config
from rl.features import RELATIVE_FEATURES


def prepare_window(df: pd.DataFrame) -> pd.DataFrame:
    """
    Re-index a slice of the feature table for use as an episode.

    The environment steps through days by integer position, so a slice
    taken out of the middle of the panel has to be renumbered from zero
    or the first step would look for a day that is not there.

    :param df: (df) feature-table rows covering the desired window
    :return: (df) same rows, sorted and indexed 0..n_days-1
    """
    out = df.sort_values(["date", "tic"], ignore_index=True)
    out.index = out["date"].factorize()[0]
    return out


def calibrate_turbulence(
    train_df: pd.DataFrame, quantile: float = rl_config.TURBULENCE_QUANTILE
) -> float:
    """
    Turbulence level above which the gate halts trading.

    Taken as a quantile of turbulence over the training window only.
    Using the whole sample would set the threshold partly according to
    how turbulent the evaluation period turned out to be, which is
    information the agent could not have had.

    Lives here rather than in the training loop so the evaluator can
    apply the identical gate to the passive baselines without importing
    Stable-Baselines3.

    :param train_df: (df) feature rows for the training window
    :param quantile: (float) quantile of training turbulence to use
    :return: (float) the threshold
    """
    per_date = train_df.drop_duplicates("date")[TURBULENCE].dropna()
    return float(per_date.quantile(quantile))


class StockTradingEnv(gym.Env):
    """
    A multi-stock trading environment over a fixed universe.

    One step is one trading day. Actions arrive in [-1, 1] per stock.
    Under the "trade" scheme negative sells, positive buys, and the
    magnitude is the fraction of the per-trade cap to commit. Under
    "tilt" each action sets the stock's target weight around 1/N (see
    rl/config.py). Either way, sells execute before buys so that
    proceeds are available to fund purchases within the same step.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        df: pd.DataFrame,
        initial_capital: float = settings.INITIAL_CAPITAL,
        cost_pct: float = settings.TRANSACTION_COST_PCT,
        reward_scaling: float = None,
        opening_shares=None,
        turbulence_threshold: float = None,
        reward_mode: str = None,
        action_mode: str = None,
        feature_set: str = None,
    ):
        """
        :param df: (df) feature table covering this episode's window,
            indexed by trading-day number as prepare_window leaves it
        :param initial_capital: (float) starting cash
        :param cost_pct: (float) charged on the value of every trade
        :param reward_scaling: (float) multiplier on the raw reward
        :param opening_shares: (array) holdings carried in from a
            previous window, or None to start flat. Walk-forward
            evaluation runs the trade period in consecutive chunks, and
            the portfolio has to continue across the boundary - resetting
            to all cash each quarter would silently liquidate the book
            and invent a new equity curve.
        :param turbulence_threshold: (float) reading above which trading
            halts, or None to disable the gate. Must be calibrated on
            training data only.
        :param reward_mode: (str) "absolute" or "excess", defaulting to
            rl_config.REWARD_MODE
        :param action_mode: (str) "trade" or "tilt", defaulting to
            rl_config.ACTION_MODE. Under "tilt" an episode that starts
            flat opens fully invested at 1/N; one carrying holdings in
            keeps them.
        :param feature_set: (str) "basic" or "relative", defaulting to
            rl_config.FEATURE_SET. "relative" needs the columns added by
            rl.features.add_relative_features.
        """
        super().__init__()

        self.df = df
        self.tickers = sorted(df["tic"].unique())
        self.n_stocks = len(self.tickers)
        self.n_days = df.index.max() + 1

        self.initial_capital = float(initial_capital)
        self.cost_pct = float(cost_pct)

        self.reward_mode = reward_mode or rl_config.REWARD_MODE
        if self.reward_mode not in ("excess", "absolute", "risk"):
            raise ValueError(
                f"reward_mode must be 'excess', 'absolute' or 'risk', got "
                f"{self.reward_mode!r}."
            )
        if reward_scaling is None:
            reward_scaling = {
                "excess": rl_config.EXCESS_REWARD_SCALING,
                "risk": rl_config.RISK_REWARD_SCALING,
            }.get(self.reward_mode, rl_config.REWARD_SCALING)
        self.reward_scaling = float(reward_scaling)

        self.action_mode = action_mode or rl_config.ACTION_MODE
        if self.action_mode not in ("trade", "tilt"):
            raise ValueError(
                f"action_mode must be 'trade' or 'tilt', got "
                f"{self.action_mode!r}."
            )
        # A book carried in from the previous walk-forward chunk is
        # continued as it is; only a flat start buys into 1/N.
        self.carries_book = opening_shares is not None

        if opening_shares is None:
            self.opening_shares = np.zeros(self.n_stocks)
        else:
            self.opening_shares = np.asarray(
                opening_shares, dtype=float
            ).copy()
            if self.opening_shares.shape != (self.n_stocks,):
                raise ValueError(
                    f"opening_shares must have {self.n_stocks} entries, "
                    f"got {self.opening_shares.shape}."
                )

        self.feature_set = feature_set or rl_config.FEATURE_SET
        if self.feature_set == "basic":
            columns = INDICATORS
        elif self.feature_set == "relative":
            columns = INDICATORS + RELATIVE_FEATURES
            absent = [c for c in RELATIVE_FEATURES if c not in df.columns]
            if absent:
                raise ValueError(
                    f"feature_set 'relative' needs columns {absent}; add "
                    f"them with rl.features.add_relative_features."
                )
        else:
            raise ValueError(
                f"feature_set must be 'basic' or 'relative', got "
                f"{self.feature_set!r}."
            )

        # Cache the panel as arrays once. Pulling cross-sections out of
        # a DataFrame every step dominates run time otherwise, and
        # training touches every day thousands of times.
        self._prices = np.empty((self.n_days, self.n_stocks))
        self._features = np.empty((self.n_days, self.n_stocks * len(columns)))
        self._turbulence = np.zeros(self.n_days)
        has_turbulence = TURBULENCE in df.columns

        for day in range(self.n_days):
            rows = df.loc[day].sort_values("tic")
            self._prices[day] = rows["close"].to_numpy()
            values = rows[columns]
            if self.feature_set == "relative":
                # Each signal becomes the stock's percentile among the 30
                # that day, centred on zero: what matters is where it
                # stands against the others, which means the same in
                # every year.
                values = values.rank(pct=True) - 0.5
            self._features[day] = values.to_numpy().T.reshape(-1)
            if has_turbulence:
                # One market-wide value per date, repeated across the
                # day's rows, so any row will do.
                self._turbulence[day] = rows[TURBULENCE].iloc[0]

        self.turbulence_threshold = turbulence_threshold
        if turbulence_threshold is not None and not has_turbulence:
            raise ValueError(
                "A turbulence threshold was given but the panel has no "
                f"'{TURBULENCE}' column. Rebuild the feature table."
            )
        self.gated_days = 0

        # Equal-weight return of the universe for each step, used as the
        # yardstick when the reward is an excess return. Element t is the
        # benchmark's move from day t to day t+1, matching the interval
        # over which the agent's own step is scored.
        self._benchmark_step = np.zeros(self.n_days)
        if self.n_days > 1:
            growth = self._prices[1:] / self._prices[:-1] - 1.0
            self._benchmark_step[:-1] = growth.mean(axis=1)

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.n_stocks,), dtype=np.float32
        )
        # Basic: balance + prices + shares + one block per indicator.
        # Relative: cash share + weights + one block per ranked signal.
        per_stock = 2 if self.feature_set == "basic" else 1
        obs_dim = 1 + per_stock * self.n_stocks + self._features.shape[1]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self.day = 0
        self.balance = self.initial_capital
        self.shares = self.opening_shares.copy()
        self.cost_paid = 0.0
        self.traded_value = 0.0
        self.trades = 0
        self.asset_memory = []
        self.action_memory = []

    # -----------------------------------------------------------------
    # Internals
    # -----------------------------------------------------------------

    def _portfolio_value(self, day: int = None) -> float:
        """
        Cash plus the market value of holdings.

        :param day: (int) day to price at, defaulting to the current one
        :return: (float) total portfolio value
        """
        day = self.day if day is None else day
        return float(self.balance + self.shares @ self._prices[day])

    def _observation(self) -> np.ndarray:
        """
        Assemble the state vector.

        :return: (array) [balance, prices, shares, indicator blocks]
            under "basic"; [cash share, weights, ranked signal blocks]
            under "relative"
        """
        if self.feature_set == "relative":
            value = self._portfolio_value()
            held = self.shares * self._prices[self.day]
            obs = np.concatenate(
                (
                    [self.balance / value],
                    held / value,
                    self._features[self.day],
                )
            )
            return obs.astype(np.float32)

        obs = np.concatenate(
            (
                [self.balance],
                self._prices[self.day],
                self.shares,
                self._features[self.day],
            )
        )
        return obs.astype(np.float32)

    def _sell(self, index: int, value: float) -> None:
        """
        Sell up to `value` rupees of one stock.

        :param index: (int) position in the ticker list
        :param value: (float) rupee amount to sell, positive
        """
        price = self._prices[self.day][index]
        held = self.shares[index]
        if held <= 0 or price <= 0:
            return

        qty = value / price
        if not rl_config.ALLOW_FRACTIONAL_SHARES:
            qty = np.floor(qty)
        qty = min(qty, held)
        if qty <= 0:
            return

        proceeds = qty * price
        fee = proceeds * self.cost_pct

        self.shares[index] -= qty
        self.balance += proceeds - fee
        self.cost_paid += fee
        self.traded_value += proceeds
        self.trades += 1

    def _buy(self, index: int, value: float) -> None:
        """
        Buy up to `value` rupees of one stock, funded from cash.

        :param index: (int) position in the ticker list
        :param value: (float) rupee amount to buy, positive
        """
        price = self._prices[self.day][index]
        if price <= 0:
            return

        # The fee is charged on top, so cap the spend such that outlay
        # plus fee still fits the available balance. Without this the
        # balance could be driven negative, which the paper forbids.
        affordable = self.balance / (1.0 + self.cost_pct)
        spend = min(value, affordable)
        if spend <= 0:
            return

        qty = spend / price
        if not rl_config.ALLOW_FRACTIONAL_SHARES:
            qty = np.floor(qty)
        if qty <= 0:
            return

        outlay = qty * price
        fee = outlay * self.cost_pct

        self.shares[index] += qty
        self.balance -= outlay + fee
        self.cost_paid += fee
        self.traded_value += outlay
        self.trades += 1

    def _target_weights(self, action: np.ndarray) -> np.ndarray:
        """
        Turn a tilt action into portfolio weights.

        :param action: (array) one value per stock in [-1, 1]
        :return: (array) weights summing to one, each within
            [1 - k, 1 + k] x 1/N before renormalising
        """
        tilt = 1.0 + rl_config.TILT_STRENGTH * action
        return tilt / tilt.sum()

    def _rebalance_to(self, weights: np.ndarray, value: float) -> None:
        """
        Trade the book towards target weights, skipping small gaps.

        The last buy can fall slightly short of its target: the fees on
        today's trades come out of the cash that would have funded it,
        and _buy never lets the balance go negative.

        :param weights: (array) target weight per stock
        :param value: (float) portfolio value to size the targets on
        """
        prices = self._prices[self.day]
        gap = weights * value - self.shares * prices
        gap[np.abs(gap) < rl_config.TILT_NO_TRADE_BAND * value] = 0.0

        order = np.argsort(gap)
        for i in order:
            if gap[i] < 0:
                self._sell(i, -gap[i])
        for i in order[::-1]:
            if gap[i] > 0:
                self._buy(i, gap[i])

    def _enter_equal_weight(self) -> None:
        """
        Spend the opening cash on 1/N of every stock, paying costs.

        Each purchase is sized so that it and its fee fit the budget, so
        every stock gets the same rupee amount.
        """
        each = self.balance / (self.n_stocks * (1.0 + self.cost_pct))
        for i in range(self.n_stocks):
            self._buy(i, each)

    # -----------------------------------------------------------------
    # Gymnasium API
    # -----------------------------------------------------------------

    def reset(self, seed=None, options=None):
        """
        Start a fresh episode at the first day of the window.

        :return: (tuple) observation, info dict
        """
        super().reset(seed=seed)

        self.day = 0
        self.balance = self.initial_capital
        self.shares = self.opening_shares.copy()
        self.cost_paid = 0.0
        self.traded_value = 0.0
        self.trades = 0
        self.gated_days = 0
        if self.action_mode == "tilt" and not self.carries_book:
            self._enter_equal_weight()
        self.asset_memory = [self._portfolio_value()]
        self.action_memory = []

        return self._observation(), {}

    def step(self, action):
        """
        Trade on today's prices, then advance one day.

        :param action: (array) one value per stock in [-1, 1]
        :return: (tuple) observation, reward, terminated, truncated, info
        """
        action = np.clip(
            np.asarray(action, dtype=float).reshape(-1), -1.0, 1.0
        )
        self.action_memory.append(action.copy())

        opening_value = self._portfolio_value()
        gated = (
            self.turbulence_threshold is not None
            and self._turbulence[self.day] >= self.turbulence_threshold
        )

        if gated:
            # Extreme conditions: the chosen action is discarded, the
            # book is sold down to cash, and nothing is bought. The
            # per-trade cap is deliberately bypassed - it exists to stop
            # the agent taking oversized positions, whereas this is an
            # exit, and rationing it over dozens of days would defeat
            # the purpose.
            self.gated_days += 1
            for i in range(self.n_stocks):
                held = self.shares[i]
                if held > 0:
                    self._sell(i, held * self._prices[self.day][i])
        elif self.action_mode == "tilt":
            self._rebalance_to(self._target_weights(action), opening_value)
        else:
            budget = rl_config.max_trade_value(opening_value)
            amounts = action * budget

            # Sells first, largest first, so their proceeds can fund the
            # buys that follow within this same step.
            order = np.argsort(amounts)
            for i in order:
                if amounts[i] < 0:
                    self._sell(i, -amounts[i])
            for i in order[::-1]:
                if amounts[i] > 0:
                    self._buy(i, amounts[i])

        # Prices move to the next day; holdings are revalued there.
        traded_on = self.day
        self.day += 1
        closing_value = self._portfolio_value()
        self.asset_memory.append(closing_value)

        if self.reward_mode == "excess":
            # Score only what the agent is responsible for. The common
            # market move is subtracted out, so beating the equal-weight
            # portfolio is what earns reward, and simply being long earns
            # nothing.
            own = closing_value / opening_value - 1.0
            benchmark = self._benchmark_step[traded_on]
            reward = (own - benchmark) * self.reward_scaling
        elif self.reward_mode == "risk":
            # Mean-variance: the day's return less a penalty on its
            # square, so swings cost reward whichever way they go.
            own = closing_value / opening_value - 1.0
            reward = (
                own - rl_config.RISK_AVERSION * own**2
            ) * self.reward_scaling
        else:
            reward = (closing_value - opening_value) * self.reward_scaling

        terminated = self.day >= self.n_days - 1

        # The full position travels in the info dict because vectorised
        # wrappers auto-reset the moment an episode ends, which clears
        # these attributes before a caller can read them. Walk-forward
        # evaluation needs the closing book to open the next window with.
        info = {
            "portfolio_value": closing_value,
            "gated": gated,
            "gated_days": self.gated_days,
            "balance": self.balance,
            "shares": self.shares.copy(),
            "cost_paid": self.cost_paid,
            # Cumulative rupee value bought plus sold, so a caller can
            # recover turnover however the episode is sliced.
            "traded_value": self.traded_value,
            "trades": self.trades,
        }
        return self._observation(), float(reward), terminated, False, info

    def render(self):
        """Print the current day's position."""
        print(
            f"day {self.day}  value {self._portfolio_value():,.0f}  "
            f"cash {self.balance:,.0f}  trades {self.trades}"
        )

    def equity_curve(self, dates=None) -> pd.Series:
        """
        Portfolio value per step, for scoring against the baselines.

        :param dates: (index) dates to label the curve with, defaulting
            to the window's own trading days
        :return: (series) portfolio value indexed by date
        """
        if dates is None:
            dates = self.df["date"].drop_duplicates().to_numpy()
        return pd.Series(
            self.asset_memory, index=dates[: len(self.asset_memory)]
        )
