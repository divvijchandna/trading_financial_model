"""
Walk-forward PPO training and trading.

Run from the repo root, after the preprocessor:

    python -m rl.train_ppo --smoke      quick end-to-end check
    python -m rl.train_ppo              full run

The paper continues training the agent during the trading stage so it
tracks changing market dynamics. Done carelessly that is simply
lookahead, so the loop here is strictly walk-forward:

    fit on everything before quarter Q  ->  trade quarter Q
    fit on everything before quarter Q+1 ->  trade quarter Q+1
    ...

At every point the policy has only ever seen data preceding the days it
is about to trade. The portfolio itself carries across the boundaries,
so the equity curve is one continuous account rather than a series of
restarts.

Refits are warm-started from the previous policy. Training from scratch
each quarter would discard everything learned so far and cost roughly
ten times the compute.
"""

import argparse
import copy
import os
import sys

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import settings
from data_pipeline.modules.preprocessor import load_features
from rl import config as rl_config
from rl.env import StockTradingEnv, prepare_window


def make_vec_env(window: pd.DataFrame, capital: float, shares=None):
    """
    Wrap one window in the vectorised env Stable-Baselines3 expects.

    :param window: (df) feature rows for this window, day-indexed
    :param capital: (float) opening cash
    :param shares: (array) holdings carried in, or None to start flat
    :return: (VecEnv) single-environment vector wrapper
    """

    def build():
        return StockTradingEnv(
            window, initial_capital=capital, opening_shares=shares
        )

    return DummyVecEnv([build])


def wrap_normalise(vec, obs_rms=None, training: bool = True):
    """
    Add observation scaling, seeded with statistics already gathered.

    A VecNormalize instance cannot be re-pointed at a different
    environment, so each window gets a fresh wrapper and the running
    mean and variance are copied across instead. Those statistics are
    the part worth preserving; the wrapper is disposable.

    :param vec: (VecEnv) environment to wrap
    :param obs_rms: (RunningMeanStd) statistics to start from, or None
    :param training: (bool) whether to keep updating the statistics
    :return: (VecNormalize) wrapped environment
    """
    env = VecNormalize(vec, norm_obs=True, norm_reward=False)
    if obs_rms is not None:
        env.obs_rms = copy.deepcopy(obs_rms)
    env.training = training
    return env


def quarter_bounds(trade_dates, step: int) -> list:
    """
    Split the trade period into consecutive chunks of trading days.

    :param trade_dates: (index) every trading day to be traded
    :param step: (int) chunk length in trading days
    :return: (list) (start_date, end_date) pairs covering the period
    """
    bounds = []
    for begin in range(0, len(trade_dates), step):
        stop = begin + step
        chunk = trade_dates[begin:stop]
        # A final stub of one day cannot be stepped through, since the
        # environment needs a next day to price the result against.
        if len(chunk) < 2:
            break
        bounds.append((chunk[0], chunk[-1]))
    return bounds


def fit(model, train_df: pd.DataFrame, timesteps: int, obs_rms=None):
    """
    Fit PPO on a training window, warm-starting when a model exists.

    :param model: (PPO) existing policy, or None to create one
    :param train_df: (df) feature rows to train on
    :param timesteps: (int) environment steps to train for
    :param obs_rms: (RunningMeanStd) scaling statistics so far
    :return: (tuple) the model and the updated statistics
    """
    window = prepare_window(train_df)
    env = make_vec_env(window, settings.INITIAL_CAPITAL)

    if rl_config.NORMALISE_OBSERVATIONS:
        env = wrap_normalise(env, obs_rms, training=True)

    if model is None:
        model = PPO(
            "MlpPolicy",
            env,
            seed=rl_config.SEED,
            verbose=0,
            **rl_config.PPO_KWARGS,
        )
    else:
        model.set_env(env)

    model.learn(total_timesteps=timesteps, reset_num_timesteps=False)

    stats = env.obs_rms if rl_config.NORMALISE_OBSERVATIONS else None
    return model, stats


def trade(model, window: pd.DataFrame, capital: float, shares, obs_rms):
    """
    Run the current policy across one window without learning.

    :param model: (PPO) trained policy
    :param window: (df) feature rows for the window, day-indexed
    :param capital: (float) opening cash
    :param shares: (array) holdings carried in
    :param obs_rms: (RunningMeanStd) scaling statistics, frozen here
    :return: (tuple) equity series, closing cash, closing holdings
    """
    env = StockTradingEnv(
        window, initial_capital=capital, opening_shares=shares
    )
    vec = DummyVecEnv([lambda: env])

    if obs_rms is not None:
        # Frozen: trading must not update the scaler, or observations
        # would be standardised using their own future.
        vec = wrap_normalise(vec, obs_rms, training=False)

    # Values are collected from the info dicts as they arrive, not read
    # off the environment afterwards: the vectorised wrapper auto-resets
    # on termination, which would clear the book before it can be read.
    opening = env.asset_memory[0] if env.asset_memory else None
    values, last = [], None

    obs = vec.reset()
    if opening is None:
        opening = env.asset_memory[0]

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, infos = vec.step(action)
        last = infos[0]
        values.append(last["portfolio_value"])
        if done[0]:
            break

    dates = window["date"].drop_duplicates().to_numpy()
    series = [opening] + values
    curve = pd.Series(series, index=dates[: len(series)])
    return curve, last["balance"], np.asarray(last["shares"], dtype=float)


def walk_forward(df: pd.DataFrame, initial_steps: int, refit_steps: int):
    """
    Train, then trade the held-out period quarter by quarter.

    :param df: (df) the whole feature table
    :param initial_steps: (int) timesteps for the first fit
    :param refit_steps: (int) timesteps for each quarterly refit
    :return: (tuple) equity series across the trade period, and the model
    """
    train_df = df[df["date"] <= rl_config.TRAIN_END]
    trade_df = df[df["date"] >= rl_config.TRADE_START]
    trade_dates = np.array(sorted(trade_df["date"].unique()))

    print(
        f"train: {train_df['date'].min().date()} -> "
        f"{train_df['date'].max().date()} "
        f"({train_df['date'].nunique()} days)"
    )
    print(
        f"trade: {pd.Timestamp(trade_dates[0]).date()} -> "
        f"{pd.Timestamp(trade_dates[-1]).date()} "
        f"({len(trade_dates)} days)"
    )

    chunks = quarter_bounds(trade_dates, rl_config.RETRAIN_EVERY)
    print(
        f"walk-forward: {len(chunks)} chunks of "
        f"{rl_config.RETRAIN_EVERY} days\n"
    )

    print(f"initial fit on {initial_steps:,} steps...")
    model, obs_rms = fit(None, train_df, initial_steps)

    capital = settings.INITIAL_CAPITAL
    shares = None
    curves = []

    for i, (start, end) in enumerate(chunks, start=1):
        if i > 1:
            # Everything strictly before this chunk is now fair game to
            # learn from, including the quarters already traded.
            seen = df[df["date"] < start]
            model, obs_rms = fit(model, seen, refit_steps, obs_rms)

        window = prepare_window(
            trade_df[(trade_df["date"] >= start) & (trade_df["date"] <= end)]
        )
        curve, capital, shares = trade(model, window, capital, shares, obs_rms)
        curves.append(curve)

        print(
            f"  chunk {i:2d}/{len(chunks)}  "
            f"{pd.Timestamp(start).date()} -> {pd.Timestamp(end).date()}  "
            f"value {curve.iloc[-1]:>16,.0f}"
        )

    equity = pd.concat(curves)
    equity = equity[~equity.index.duplicated(keep="first")]
    return equity, model


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Walk-forward PPO training and trading."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="tiny timestep budget, to check the loop runs end to end",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=rl_config.TIMESTEPS_INITIAL,
        help="timesteps for the initial fit",
    )
    parser.add_argument(
        "--retrain-timesteps",
        type=int,
        default=rl_config.TIMESTEPS_RETRAIN,
        help="timesteps for each quarterly refit",
    )
    args = parser.parse_args(argv)

    initial_steps, refit_steps = args.timesteps, args.retrain_timesteps
    if args.smoke:
        initial_steps, refit_steps = 2048, 512
        print("SMOKE RUN - timestep budget is far too small to learn\n")

    df = load_features()
    equity, model = walk_forward(df, initial_steps, refit_steps)

    os.makedirs(rl_config.MODEL_DIR, exist_ok=True)
    os.makedirs(rl_config.RESULTS_DIR, exist_ok=True)

    tag = "smoke" if args.smoke else "ppo"
    model_path = os.path.join(rl_config.MODEL_DIR, f"{tag}_walkforward")
    curve_path = os.path.join(rl_config.RESULTS_DIR, f"{tag}_equity.csv")

    model.save(model_path)
    equity.to_csv(curve_path, header=["portfolio_value"])

    total = equity.iloc[-1] / settings.INITIAL_CAPITAL - 1.0
    print(f"\nfinal value : {equity.iloc[-1]:,.0f}")
    print(f"total return: {total:.1%}")
    print(f"model  -> {model_path}.zip")
    print(f"equity -> {curve_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
