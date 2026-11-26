"""
Score the trained agent against the passive baselines.

Run from the repo root, after a training run:

    python -m rl.evaluate                 the full run
    python -m rl.evaluate --tag smoke     a smoke run

Reports the paper's five metrics for the agent and for every baseline,
and plots the equity curves.

The one thing that makes this comparison mean anything is that every
strategy is measured over the identical window, starting from the same
capital on the same day. The agent only trades the held-out period, so
the baselines are re-scored over exactly those dates rather than over
the whole sample - otherwise the numbers would describe different
stretches of market and say nothing about skill.
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")  # No display in a terminal session.
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import settings  # noqa: E402
from data_pipeline.modules.preprocessor import (  # noqa: E402
    TURBULENCE,
    load_features,
)
from portfolio.baselines import (  # noqa: E402
    METRIC_ORDER,
    backtest_schedule,
    equal_weight,
    load_close_prices,
    performance_metrics,
)
from portfolio.mean_variance import (  # noqa: E402
    REBALANCE_FREQ,
    walk_forward_schedule,
)
from rl import config as rl_config  # noqa: E402
from rl import manifest  # noqa: E402
from rl.env import calibrate_turbulence  # noqa: E402


def load_agent_curve(tag: str) -> pd.Series:
    """
    Read an equity curve saved by the training run.

    :param tag: (str) run label, matching what train_ppo saved
    :return: (series) portfolio value indexed by date
    """
    path = os.path.join(rl_config.RESULTS_DIR, f"{tag}_equity.csv")
    if not os.path.exists(path):
        raise SystemExit(
            f"No equity curve at {path}. Run "
            f"'python -m rl.train_ppo"
            f"{' --smoke' if tag == 'smoke' else ''}' first."
        )

    curve = pd.read_csv(path, index_col=0, parse_dates=True)
    return curve.iloc[:, 0]


def build_baselines(
    prices: pd.DataFrame,
    window: pd.DatetimeIndex,
    in_cash=None,
    detail: bool = False,
) -> dict:
    """
    Score every passive baseline over the agent's exact window.

    :param prices: (df) full close-price history, needed so the
        covariance estimates have something to look back on
    :param window: (index) the dates the agent traded
    :param in_cash: (array) one bool per window date, True where the
        turbulence gate holds the portfolio in cash, or None for none
    :param detail: (bool) return each strategy's activity frame
        (equity, traded_value, cash) instead of its equity alone
    :return: (dict) strategy name -> equity series, or frame
    """
    traded = prices.loc[window]
    start = window[0]

    curves = {
        "1/N buy-hold": equal_weight(traded, in_cash=in_cash, detail=detail),
        "1/N quarterly": equal_weight(
            traded, rebalance=REBALANCE_FREQ, in_cash=in_cash, detail=detail
        ),
    }

    for label, solver in (
        ("min-variance", "min_variance"),
        ("max-Sharpe", "max_sharpe"),
    ):
        schedule = walk_forward_schedule(prices, solver, start=start)
        schedule = {d: w for d, w in schedule.items() if d >= start}
        curves[label] = backtest_schedule(
            traded, schedule, in_cash=in_cash, detail=detail
        )

    return curves


def gate_mask(window: pd.DatetimeIndex) -> tuple:
    """
    The agent's turbulence gate, expressed as days to sit in cash.

    Calibrated exactly as training calibrates it: a quantile of
    turbulence over every session before the first traded day, which is
    the training window in both phases. It is computed here rather than
    read from the run's manifest so gated baselines exist even for a run
    trained with the gate off - the comparison that tells the gate's
    contribution apart from the agent's.

    :param window: (index) the dates the agent traded
    :return: (tuple) bool array per window date, and the threshold
    """
    panel = load_features()
    turbulence = panel.drop_duplicates("date").set_index("date")[TURBULENCE]
    threshold = calibrate_turbulence(panel[panel["date"] < window[0]])
    flagged = turbulence.reindex(window).to_numpy() >= threshold
    return flagged, threshold


def metrics_table(curves: dict) -> str:
    """
    Render every strategy's metrics as an aligned table.

    :param curves: (dict) strategy name -> equity series
    :return: (str) printable table
    """
    results = {
        name: performance_metrics(curve, initial=settings.INITIAL_CAPITAL)
        for name, curve in curves.items()
    }

    names = list(results)
    width = max(max(len(n) for n in names), 12) + 3
    header = "metric".ljust(20) + "".join(n.rjust(width) for n in names)
    lines = [header, "-" * len(header)]

    for metric in METRIC_ORDER:
        row = metric.replace("_", " ").ljust(20)
        for name in names:
            value = results[name][metric]
            cell = (
                f"{value:.2f}" if metric == "sharpe_ratio" else f"{value:.1%}"
            )
            row += cell.rjust(width)
        lines.append(row)

    return "\n".join(lines)


def plot_curves(
    curves: dict, agent_name: str, path: str, note: str = ""
) -> None:
    """
    Plot cumulative return and drawdown for every strategy.

    :param curves: (dict) strategy name -> equity series
    :param agent_name: (str) which key is the agent, drawn emphasised
    :param path: (str) file to write the figure to
    :param note: (str) appended to the title, e.g. which baselines
    """
    fig, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(12, 9),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )

    for name, curve in curves.items():
        agent = name == agent_name
        growth = curve / settings.INITIAL_CAPITAL - 1.0
        top.plot(
            curve.index,
            growth * 100.0,
            label=name,
            linewidth=2.4 if agent else 1.3,
            color="black" if agent else None,
            zorder=5 if agent else 2,
        )
        drawdown = (curve / curve.cummax() - 1.0) * 100.0
        bottom.plot(
            curve.index,
            drawdown,
            label=name,
            linewidth=2.4 if agent else 1.3,
            color="black" if agent else None,
            zorder=5 if agent else 2,
        )

    top.set_title(
        f"PPO agent vs passive baselines{note}, "
        f"{curves[agent_name].index[0].date()} to "
        f"{curves[agent_name].index[-1].date()}"
    )
    top.set_ylabel("cumulative return (%)")
    top.axhline(0.0, color="grey", linewidth=0.8, zorder=1)
    top.legend(loc="upper left", frameon=False)
    top.grid(alpha=0.25)

    bottom.set_ylabel("drawdown (%)")
    bottom.set_xlabel("date")
    bottom.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Score the trained agent against the baselines."
    )
    parser.add_argument(
        "--tag",
        default="ppo",
        help="which run to evaluate (default: ppo, or use smoke)",
    )
    args = parser.parse_args(argv)

    agent = load_agent_curve(args.tag)
    prices = load_close_prices()

    window = prices.index.intersection(agent.index)
    if len(window) != len(agent):
        # The agent's dates must all be real sessions in the panel, or
        # the baselines cannot be priced on the same days.
        missing = len(agent) - len(window)
        raise SystemExit(
            f"{missing} of the agent's dates are not in the price panel; "
            f"the equity curve and the feature table disagree."
        )

    agent = agent.loc[window]
    label = f"PPO ({args.tag})"

    curves = {label: agent}
    curves.update(build_baselines(prices, window))

    print(
        f"window: {window[0].date()} -> {window[-1].date()} "
        f"({len(window)} sessions)"
    )
    print(f"capital: {settings.INITIAL_CAPITAL:,}")
    print(
        f"costs:   {settings.TRANSACTION_COST_PCT:.2%} per trade, "
        f"risk-free {settings.RISK_FREE_RATE:.1%}\n"
    )
    print(metrics_table(curves))

    # Rank on the risk-adjusted measure the paper leads with.
    ranked = sorted(
        curves,
        key=lambda n: performance_metrics(
            curves[n], initial=settings.INITIAL_CAPITAL
        )["sharpe_ratio"],
        reverse=True,
    )
    print(f"\nby Sharpe: {' > '.join(ranked)}")

    agent_rank = ranked.index(label) + 1
    verdict = "beats" if agent_rank == 1 else "does not beat"
    print(
        f"the agent {verdict} every baseline "
        f"(rank {agent_rank} of {len(ranked)})"
    )

    # The same baselines again with the agent's turbulence gate applied.
    # Without this the agent's drawdown cannot be attributed: it could
    # come from what the policy learned or simply from the gate moving
    # it to cash, which any strategy could be given.
    flagged, threshold = gate_mask(window)
    gated = build_baselines(prices, window, in_cash=flagged)
    gated_curves = {label: agent}
    gated_curves.update({f"{n} +gate": c for n, c in gated.items()})
    print(
        f"\nwith the turbulence gate applied to the baselines "
        f"(halt above {threshold:.1f}, {int(flagged.sum())} of "
        f"{len(flagged)} sessions in cash):\n"
    )
    print(metrics_table(gated_curves))

    # Write the scored metrics back onto the run that produced the
    # curve, so the manifest holds configuration and outcome together.
    # The baselines are stored too: they depend on the window traded,
    # so the agent's Sharpe only means something next to theirs.
    agent_metrics = performance_metrics(
        agent, initial=settings.INITIAL_CAPITAL
    )
    baseline_metrics = {
        name: {
            k: float(v)
            for k, v in performance_metrics(
                curve, initial=settings.INITIAL_CAPITAL
            ).items()
        }
        for name, curve in curves.items()
        if name != label
    }
    gated_metrics = {
        name: {
            k: float(v)
            for k, v in performance_metrics(
                curve, initial=settings.INITIAL_CAPITAL
            ).items()
        }
        for name, curve in gated.items()
    }
    manifest.attach_results(
        args.tag,
        {
            **{k: float(v) for k, v in agent_metrics.items()},
            "sharpe_rank": agent_rank,
            "strategies_compared": len(ranked),
            "beat_all_baselines": agent_rank == 1,
            "baselines": baseline_metrics,
            "baselines_gated": gated_metrics,
            "baseline_gate_threshold": threshold,
            "baseline_gate_days": int(flagged.sum()),
        },
    )

    os.makedirs(rl_config.RESULTS_DIR, exist_ok=True)
    fig_path = os.path.join(
        rl_config.RESULTS_DIR, f"{args.tag}_comparison.png"
    )
    plot_curves(curves, label, fig_path)
    gated_path = os.path.join(
        rl_config.RESULTS_DIR, f"{args.tag}_comparison_gated.png"
    )
    plot_curves(gated_curves, label, gated_path, note=" with gate")
    print(f"\nplot -> {fig_path}")
    print(f"plot -> {gated_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
