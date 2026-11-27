"""
Walk-forward PPO training and trading.

Run from the repo root, after the preprocessor:

    python -m rl.train_ppo --smoke          quick end-to-end check
    python -m rl.train_ppo                  full run, validation phase
    python -m rl.train_ppo --phase test     full run, held-out test phase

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
import time

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import settings
from data_pipeline.modules.preprocessor import TURBULENCE, load_features
from rl import config as rl_config
from rl import manifest
from rl.env import StockTradingEnv, calibrate_turbulence, prepare_window
from rl.features import add_relative_features


def turbulence_threshold(train_df: pd.DataFrame) -> float:
    """
    Calibrate the trading-halt threshold from the training period.

    See rl.env.calibrate_turbulence for how it is taken.

    :param train_df: (df) feature rows for the training window
    :return: (float) turbulence level above which trading halts, or None
        when the gate is switched off
    """
    if not rl_config.TURBULENCE_GATE:
        return None

    return calibrate_turbulence(train_df)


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


def fit(
    model,
    train_df: pd.DataFrame,
    timesteps: int,
    obs_rms=None,
    seed: int = None,
):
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
            seed=rl_config.SEED if seed is None else seed,
            verbose=0,
            **rl_config.PPO_KWARGS,
        )
    else:
        model.set_env(env)

    model.learn(total_timesteps=timesteps, reset_num_timesteps=False)

    stats = env.obs_rms if rl_config.NORMALISE_OBSERVATIONS else None
    return model, stats


def trade(
    model,
    window: pd.DataFrame,
    capital: float,
    shares,
    obs_rms,
    threshold=None,
):
    """
    Run the current policy across one window without learning.

    :param model: (PPO) trained policy
    :param window: (df) feature rows for the window, day-indexed
    :param capital: (float) opening cash
    :param shares: (array) holdings carried in
    :param obs_rms: (RunningMeanStd) scaling statistics, frozen here
    :return: (tuple) equity series, closing cash, closing holdings,
        days gated, and an activity frame on the equity's dates: rupees
        traded in the step ending on each date, and cash held at its
        close
    """
    env = StockTradingEnv(
        window,
        initial_capital=capital,
        opening_shares=shares,
        turbulence_threshold=threshold,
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

    # Read after the reset, which under the tilt scheme may already have
    # bought into 1/N: that entry belongs to the opening row.
    previous = env.traded_value
    traded, cash = [previous], [env.balance]

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, infos = vec.step(action)
        if last is not None:
            previous = last["traded_value"]
        last = infos[0]
        values.append(last["portfolio_value"])
        traded.append(last["traded_value"] - previous)
        cash.append(last["balance"])
        if done[0]:
            break

    dates = window["date"].drop_duplicates().to_numpy()
    series = [opening] + values
    index = dates[: len(series)]
    curve = pd.Series(series, index=index)
    activity = pd.DataFrame(
        {"traded_value": traded, "cash": cash}, index=index
    )
    return (
        curve,
        last["balance"],
        np.asarray(last["shares"], dtype=float),
        last["gated_days"],
        activity,
    )


def walk_forward(
    df: pd.DataFrame,
    initial_steps: int,
    refit_steps: int,
    seed: int = None,
    phase: str = rl_config.DEFAULT_PHASE,
):
    """
    Train, then trade the held-out period quarter by quarter.

    :param df: (df) the whole feature table
    :param initial_steps: (int) timesteps for the first fit
    :param refit_steps: (int) timesteps for each quarterly refit
    :param phase: (str) which entry of rl_config.PHASES to run
    :return: (tuple) equity series across the trade period, the model,
        run statistics, and the matching activity frame (see trade)
    """
    window = rl_config.PHASES[phase]

    # Anything after the phase's trade window is dropped outright rather
    # than merely not traded, so no later code path - a refit, a
    # threshold, a scaler - can reach it by accident.
    if window["trade_end"] is not None:
        df = df[df["date"] <= window["trade_end"]]

    train_df = df[df["date"] <= window["train_end"]]
    trade_df = df[df["date"] >= window["trade_start"]]
    trade_dates = np.array(sorted(trade_df["date"].unique()))

    print(f"phase: {phase}")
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

    # Calibrated once, on the training window, and then held fixed for
    # the whole evaluation. Recalibrating each quarter on newly seen
    # data would be defensible too, but a fixed threshold is what the
    # paper describes and keeps the gate's behaviour interpretable.
    threshold = turbulence_threshold(train_df)
    if threshold is None:
        print("turbulence gate: disabled\n")
    else:
        halted = train_df.drop_duplicates("date")[TURBULENCE]
        print(
            f"turbulence gate: halt above {threshold:.1f} "
            f"({rl_config.TURBULENCE_QUANTILE:.0%} of training, which "
            f"flagged {int((halted >= threshold).sum())} of "
            f"{len(halted)} training days)\n"
        )

    print(f"initial fit on {initial_steps:,} steps...")
    model, obs_rms = fit(None, train_df, initial_steps, seed=seed)

    capital = settings.INITIAL_CAPITAL
    shares = None
    curves = []
    activities = []
    total_gated = 0

    for i, (start, end) in enumerate(chunks, start=1):
        if i > 1:
            # Everything strictly before this chunk is now fair game to
            # learn from, including the quarters already traded.
            seen = df[df["date"] < start]
            model, obs_rms = fit(model, seen, refit_steps, obs_rms, seed=seed)

        window = prepare_window(
            trade_df[(trade_df["date"] >= start) & (trade_df["date"] <= end)]
        )
        curve, capital, shares, gated, activity = trade(
            model, window, capital, shares, obs_rms, threshold
        )
        curves.append(curve)
        activities.append(activity)
        total_gated += gated

        note = f"  halted {gated:2d}d" if gated else ""
        print(
            f"  chunk {i:2d}/{len(chunks)}  "
            f"{pd.Timestamp(start).date()} -> {pd.Timestamp(end).date()}  "
            f"value {curve.iloc[-1]:>16,.0f}{note}"
        )

    equity = pd.concat(curves)
    equity = equity[~equity.index.duplicated(keep="first")]
    activity = pd.concat(activities)
    activity = activity[~activity.index.duplicated(keep="first")]
    print(
        f"\nturbulence halted trading on {total_gated} of "
        f"{len(trade_dates)} sessions "
        f"({total_gated / len(trade_dates):.1%})"
    )
    stats = {
        "phase": phase,
        "train_start": str(train_df["date"].min().date()),
        "train_end": str(train_df["date"].max().date()),
        "trade_start": str(pd.Timestamp(trade_dates[0]).date()),
        "trade_end": str(pd.Timestamp(trade_dates[-1]).date()),
        "turbulence_threshold": threshold,
        "gated_days": total_gated,
        "trade_sessions": len(trade_dates),
        "chunks": len(chunks),
    }
    return equity, model, stats, activity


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
    parser.add_argument(
        "--seed",
        type=int,
        default=rl_config.SEED,
        help=(
            "random seed. Outcomes are strongly path-dependent, so a "
            "single run is one draw - sweep several seeds before "
            "comparing configurations"
        ),
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="run label, used for the model, curve and manifest names",
    )
    parser.add_argument(
        "--phase",
        choices=sorted(rl_config.PHASES),
        default=rl_config.DEFAULT_PHASE,
        help=(
            "validate (default) for comparing configurations; test only "
            "once, for the final configuration"
        ),
    )
    parser.add_argument(
        "--reward-mode",
        choices=["excess", "absolute", "risk"],
        default=None,
        help="override rl_config.REWARD_MODE for this run",
    )
    parser.add_argument(
        "--turbulence-gate",
        choices=["on", "off"],
        default=None,
        help="override rl_config.TURBULENCE_GATE for this run",
    )
    parser.add_argument(
        "--action-mode",
        choices=["trade", "tilt"],
        default=None,
        help="override rl_config.ACTION_MODE for this run",
    )
    parser.add_argument(
        "--tilt-strength",
        type=float,
        default=None,
        help="override rl_config.TILT_STRENGTH (k) for this run",
    )
    parser.add_argument(
        "--risk-aversion",
        type=float,
        default=None,
        help="override rl_config.RISK_AVERSION (lambda) for this run",
    )
    parser.add_argument(
        "--feature-set",
        choices=["basic", "relative"],
        default=None,
        help="override rl_config.FEATURE_SET for this run",
    )
    args = parser.parse_args(argv)

    if args.reward_mode is not None:
        # Set on the config module itself rather than passed down, so
        # the environments and the manifest both see the value actually
        # used - the manifest reads configuration from the module.
        rl_config.REWARD_MODE = args.reward_mode
    if args.turbulence_gate is not None:
        rl_config.TURBULENCE_GATE = args.turbulence_gate == "on"
    if args.action_mode is not None:
        rl_config.ACTION_MODE = args.action_mode
    if args.tilt_strength is not None:
        if not 0.0 < args.tilt_strength < 1.0:
            # At k >= 1 a weight could reach zero or the tilt sum could
            # vanish; the scheme is a bounded tilt, not free allocation.
            parser.error("--tilt-strength must be between 0 and 1")
        rl_config.TILT_STRENGTH = args.tilt_strength
    if args.risk_aversion is not None:
        if args.risk_aversion < 0:
            parser.error("--risk-aversion must not be negative")
        rl_config.RISK_AVERSION = args.risk_aversion
    if args.feature_set is not None:
        rl_config.FEATURE_SET = args.feature_set

    initial_steps, refit_steps = args.timesteps, args.retrain_timesteps
    if args.smoke:
        initial_steps, refit_steps = 2048, 512
        print("SMOKE RUN - timestep budget is far too small to learn\n")

    if args.phase == "test" and not args.smoke:
        print(
            "TEST PHASE - this trades the held-out window. Use it for a "
            "final configuration, not to choose between candidates.\n"
        )

    tag = args.tag or ("smoke" if args.smoke else "ppo")
    print(
        f"run '{tag}', seed {args.seed}, reward {rl_config.REWARD_MODE}, "
        f"gate {'on' if rl_config.TURBULENCE_GATE else 'off'}, "
        f"action {rl_config.ACTION_MODE}"
        + (
            f" k={rl_config.TILT_STRENGTH}"
            if rl_config.ACTION_MODE == "tilt"
            else ""
        )
        + (
            f" lambda={rl_config.RISK_AVERSION}"
            if rl_config.REWARD_MODE == "risk"
            else ""
        )
        + f", features {rl_config.FEATURE_SET}\n"
    )

    df = load_features()
    if rl_config.FEATURE_SET == "relative":
        df = add_relative_features(df)
    started = time.time()
    equity, model, stats, activity = walk_forward(
        df, initial_steps, refit_steps, seed=args.seed, phase=args.phase
    )
    duration = time.time() - started

    os.makedirs(rl_config.MODEL_DIR, exist_ok=True)
    os.makedirs(rl_config.RESULTS_DIR, exist_ok=True)

    model_path = os.path.join(rl_config.MODEL_DIR, f"{tag}_walkforward")
    curve_path = os.path.join(rl_config.RESULTS_DIR, f"{tag}_equity.csv")

    model.save(model_path)
    # Value first: readers take the first column as the equity curve.
    # Turnover and cash ride along for the comparison.
    book = pd.concat([equity.rename("portfolio_value"), activity], axis=1)
    book.to_csv(curve_path)

    # Record what produced this result while it is still to hand. A
    # number without its configuration is not a finding, and after a few
    # experiments nobody remembers which run had which settings.
    runtime = dict(stats)
    runtime.update(
        {
            "timesteps_initial": initial_steps,
            "timesteps_retrain": refit_steps,
            "total_timesteps": initial_steps
            + refit_steps * max(stats["chunks"] - 1, 0),
            "duration_sec": round(duration, 1),
            "smoke": args.smoke,
        }
    )
    record = manifest.collect(tag, args.seed, runtime)
    total = equity.iloc[-1] / settings.INITIAL_CAPITAL - 1.0
    path = manifest.save(
        record,
        {
            "final_value": float(equity.iloc[-1]),
            "cumulative_return": float(total),
            "gated_days": stats["gated_days"],
        },
    )

    print(f"\nfinal value : {equity.iloc[-1]:,.0f}")
    print(f"total return: {total:.1%}")
    print(f"took        : {duration/60:.1f} min")
    print(f"model    -> {model_path}.zip")
    print(f"equity   -> {curve_path}")
    print(f"manifest -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
