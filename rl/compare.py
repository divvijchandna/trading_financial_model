"""
Pooled comparison of the PPO agent against the passive allocations.

Run from the repo root, after training and evaluating some runs:

    python -m rl.compare                      validate phase
    python -m rl.compare --phase test         the held-out phase

rl.evaluate scores one run. This scores the experiment: every PPO
configuration traded in the phase, pooled over its seeds, against
equal weight and minimum variance - each with and without the
turbulence gate - and against equal weight scaled down to the agent's
volatility.

That last baseline is a diagnostic, not an investable strategy. The
agent holds a large share of its book in cash, so a smaller drawdown
than fully invested 1/N could be no more than lower market exposure.
Holding 1/N at whatever fraction gives the agent's volatility, with
the rest in cash, answers that: if it matches the agent's drawdown,
the agent's edge is exposure, not allocation skill. The fraction is
chosen with hindsight of the agent's volatility, which is why it can
only diagnose.

Two kinds of uncertainty are reported, and they are different things.
The spread across seeds is training randomness: rerun the same
configuration and the result moves this much. The bootstrap p-values
are sampling uncertainty in the market path: with only this many days,
how sure can one be that one strategy's Sharpe really exceeds
another's. A configuration can be stable across seeds and still not
significantly different from 1/N.

Writes a markdown report and three figures to rl/results/.
"""

import argparse
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")  # No display in a terminal session.
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import settings  # noqa: E402
from portfolio.baselines import (  # noqa: E402
    load_close_prices,
    performance_metrics,
)
from rl import config as rl_config  # noqa: E402
from rl import manifest  # noqa: E402
from rl.evaluate import build_baselines, gate_mask  # noqa: E402

# Strategies drawn in the figures, so they stay legible. Every baseline
# still appears in the tables. Volatility-matched 1/N joins them for
# each PPO arm that could be matched.
CORE_BASELINES = ["1/N buy-hold", "min-variance"]
VOL_MATCHED = "1/N vol-matched"

# Fixed colour per entity, never by rank, so a strategy keeps its colour
# across every figure and whichever arms happen to be present.
# Categorical slots 1-5 of the reference palette, validated for colour
# vision deficiency on the light surface.
COLOURS = {
    "PPO, gate on": "#2a78d6",
    "1/N buy-hold": "#eb6834",
    "min-variance": "#1baf7a",
    "1/N vol-matched": "#eda100",
    "PPO, gate off": "#e87ba4",
}
# Slots 6-8, handed to the other configurations drawn in a report, in
# order of their names, so a configuration keeps one colour throughout
# that report.
FREE_COLOURS = ["#008300", "#6250d6", "#e34948"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Circular block bootstrap. Ten-day blocks keep the short-range
# dependence in daily returns - volatility clusters - that resampling
# single days would destroy and so understate the uncertainty.
BOOTSTRAP_BLOCK = 10
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 0
SIGNIFICANCE = 0.05


# ---------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------
def arm_label(gate, action, k, reward, risk, features) -> str:
    """
    Name a PPO configuration by how it departs from the original.

    The control - gate off, trades, absolute reward, basic features -
    reads "PPO, gate off"; each change adds its own tag.
    """
    parts = [f"gate {'on' if gate else 'off'}"]
    if action == "tilt":
        parts.append(f"tilt k={k:g}")
    if reward == "risk":
        parts.append(f"risk λ={risk:g}")
    elif reward == "excess":
        parts.append("excess reward")
    if features == "relative":
        parts.append("relative features")
    return "PPO, " + ", ".join(parts)


def load_arms(phase: str, rewards=None, prefixes=None) -> dict:
    """
    Group the phase's finished runs into PPO configurations.

    Reads the run manifests directly rather than the index, so a sweep
    still writing to the index cannot be disturbed.

    :param phase: (str) validate or test
    :param rewards: (list) reward modes to include, or None for all
    :param prefixes: (list) include only runs whose tag starts with one
        of these, or None for all
    :return: (dict) arm label -> {"config_id", "curves": {tag: series},
        "activity": {tag: frame of traded_value and cash, or None for
        runs logged before turnover was recorded}}
    """
    groups = {}
    for path in sorted(glob.glob(os.path.join(manifest.RUNS_DIR, "*.json"))):
        with open(path) as handle:
            run = json.load(handle)

        if run.get("runtime", {}).get("smoke"):
            continue
        if manifest.phase_of(run) != phase:
            continue
        if prefixes and not run["tag"].startswith(tuple(prefixes)):
            continue
        mode = manifest.reward_mode_of(run)
        if rewards is not None and mode not in rewards:
            continue

        curve_path = os.path.join(
            rl_config.RESULTS_DIR, f"{run['tag']}_equity.csv"
        )
        if not os.path.exists(curve_path):
            continue
        book = pd.read_csv(curve_path, index_col=0, parse_dates=True)

        cid = manifest.config_id(run)
        rl = run.get("rl_config", {})
        if cid not in groups:
            groups[cid] = {
                "label": arm_label(
                    rl.get("TURBULENCE_GATE", True),
                    manifest.action_mode_of(run),
                    rl.get("TILT_STRENGTH"),
                    mode,
                    rl.get("RISK_AVERSION"),
                    rl.get("FEATURE_SET", "basic"),
                ),
                "curves": {},
                "activity": {},
            }
        group = groups[cid]
        group["curves"][run["tag"]] = book.iloc[:, 0]
        logged = {"traded_value", "cash"} <= set(book.columns)
        group["activity"][run["tag"]] = book if logged else None

    labels = {}
    for cid, group in groups.items():
        label = group["label"]
        if label in labels:
            # Two configurations differing in something else, such as
            # the timestep budget: keep them apart by their id.
            label += f" [{cid}]"
        labels[label] = {
            "config_id": cid,
            "curves": group["curves"],
            "activity": group["activity"],
        }
    return labels


def choose_plotted(arms: dict, limit: int = 4) -> list:
    """
    The PPO configurations drawn in the line and bar figures.

    With more than `limit` configurations the figures become unreadable,
    so they show the ones with fixed colours (the original gate on/off
    agents) plus the highest mean Sharpe among the rest. Every
    configuration still appears in the tables and the seed figure.

    :return: (list) arm labels, in their original order
    """
    if len(arms) <= limit:
        return list(arms)
    fixed = [label for label in arms if label in COLOURS]
    others = sorted(
        (label for label in arms if label not in COLOURS),
        key=lambda label: -pooled(arms[label]["curves"])["sharpe_ratio"],
    )
    room = max(limit - len(fixed), 0)
    keep = set(fixed) | set(others[: min(room, len(FREE_COLOURS))])
    return [label for label in arms if label in keep]


# ---------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------
def volatility_matched(full: pd.Series, target_vol: float) -> tuple:
    """
    Hold a fraction of the book in a portfolio and the rest in cash.

    Bought once and never rebalanced: f of the capital goes into the
    portfolio and grows with it, the remainder sits in cash earning
    nothing, as the agent's cash does. f is found by bisection so the
    blend's annualised volatility equals the target.

    :param full: (series) the fully invested portfolio's equity
    :param target_vol: (float) annualised volatility to match
    :return: (tuple) blended equity series, and the fraction invested
    """
    capital = settings.INITIAL_CAPITAL

    def blend(f):
        return f * full + (1.0 - f) * capital

    def vol(f):
        daily = blend(f).pct_change().dropna()
        return float(daily.std()) * np.sqrt(settings.TRADING_DAYS_PER_YEAR)

    if target_vol >= vol(1.0):
        return full, 1.0

    low, high = 0.0, 1.0
    for _ in range(60):
        mid = (low + high) / 2.0
        if vol(mid) < target_vol:
            low = mid
        else:
            high = mid
    f = (low + high) / 2.0
    return blend(f).rename("equity"), f


def core(baselines: dict) -> list:
    """The baselines drawn in the figures, in a fixed order."""
    return CORE_BASELINES + [n for n in baselines if n.startswith(VOL_MATCHED)]


# ---------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------
def metrics(curve: pd.Series) -> dict:
    """The five metrics, against the committed capital."""
    return performance_metrics(curve, initial=settings.INITIAL_CAPITAL)


def activity_stats(curve: pd.Series, activity) -> dict:
    """
    How hard a strategy trades, and how much of it sits in cash.

    Turnover is one-way and annual: half the value bought plus sold,
    over the average portfolio value, per year. The initial purchase
    counts, for the agent and the baselines alike, so a buy-and-hold
    portfolio over three years shows about 17% a year from entry alone.

    :param curve: (series) equity indexed by date
    :param activity: (df) traded_value and cash on the same dates, or
        None when the run predates turnover logging
    :return: (dict) turnover and cash_share, NaN without a log
    """
    if activity is None:
        return {"turnover": np.nan, "cash_share": np.nan}
    years = (len(curve) - 1) / settings.TRADING_DAYS_PER_YEAR
    one_way = activity["traded_value"].sum() / 2.0
    return {
        "turnover": float(one_way / curve.mean() / years),
        "cash_share": float((activity["cash"] / curve).mean()),
    }


def pooled(curves: dict) -> dict:
    """
    Mean of each metric across seeds, with Sharpe's spread.

    :param curves: (dict) tag -> equity series
    :return: (dict) mean metrics plus sharpe_se and sharpe range
    """
    frame = pd.DataFrame({tag: metrics(c) for tag, c in curves.items()}).T
    out = frame.mean().to_dict()
    n = len(frame)
    sharpe = frame["sharpe_ratio"]
    out["n"] = n
    out["sharpe_se"] = (
        float(sharpe.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    )
    out["sharpe_min"] = float(sharpe.min())
    out["sharpe_max"] = float(sharpe.max())
    return out


def combine(arm: dict) -> tuple:
    """
    One book made of all of an arm's seeds, capital split equally.

    Each trained agent runs its own account on a 1/n share of the
    capital, so the combined equity is the mean of their curves. Costs
    are already inside each curve. Trades are not netted between the
    agents as they would be inside a single account, so the combined
    turnover is an upper bound.

    :param arm: (dict) as load_arms returns
    :return: (tuple) combined equity series, and its activity frame or
        None if any seed predates turnover logging
    """
    equity = pd.DataFrame(arm["curves"]).mean(axis=1).rename("equity")
    logs = list(arm["activity"].values())
    activity = None
    if all(log is not None for log in logs):
        activity = sum(log[["traded_value", "cash"]] for log in logs) / len(
            logs
        )
    return equity, activity


def yearly(curve: pd.Series) -> pd.DataFrame:
    """
    The five metrics within each calendar year.

    Each year is measured from the previous year's last close, so its
    first day's return is counted. The first year is measured from the
    committed capital, so the entry cost falls in it, as it does in the
    full-period figures.

    :param curve: (series) equity indexed by date
    :return: (df) one row per year
    """
    rows = {}
    years = sorted(set(curve.index.year))
    for i, year in enumerate(years):
        segment = curve[curve.index.year == year]
        if i == 0:
            start = settings.INITIAL_CAPITAL
        else:
            start = float(curve[curve.index.year < year].iloc[-1])
            prior = pd.Series([start], index=[segment.index[0]])
            segment = pd.concat([prior, segment])
        rows[year] = performance_metrics(segment, initial=start)
        rows[year]["sessions"] = int((curve.index.year == year).sum())
    return pd.DataFrame(rows).T


def bootstrap_sharpe_diff(a: pd.Series, b: pd.Series) -> dict:
    """
    Is strategy a's Sharpe really different from strategy b's?

    Pairs the two daily return series by date and resamples them
    together in circular blocks, so whatever both strategies did on a
    given stretch of market stays aligned. Each resample's Sharpe is
    computed exactly as performance_metrics computes it - compounded
    return less the risk-free rate, over annualised volatility - so the
    test is of the figure actually reported.

    :param a: (series) equity of the first strategy
    :param b: (series) equity of the second, on the same dates
    :return: (dict) observed difference, 95% interval, two-sided p
    """
    ra = a.pct_change().dropna().to_numpy()
    rb = b.pct_change().dropna().to_numpy()
    n = len(ra)
    periods = settings.TRADING_DAYS_PER_YEAR
    rf = settings.RISK_FREE_RATE

    def sharpe(r):
        # r is (samples, days). Log-sum rather than a product, which
        # would underflow nothing here but is the stabler habit.
        growth = np.exp(np.log1p(r).sum(axis=-1) * periods / r.shape[-1])
        vol = r.std(axis=-1, ddof=1) * np.sqrt(periods)
        return (growth - 1.0 - rf) / vol

    observed = float(sharpe(ra) - sharpe(rb))

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    blocks = int(np.ceil(n / BOOTSTRAP_BLOCK))
    starts = rng.integers(0, n, size=(BOOTSTRAP_SAMPLES, blocks))
    idx = (starts[:, :, None] + np.arange(BOOTSTRAP_BLOCK)) % n
    idx = idx.reshape(BOOTSTRAP_SAMPLES, -1)[:, :n]

    diffs = sharpe(ra[idx]) - sharpe(rb[idx])
    low, high = np.quantile(diffs, [0.025, 0.975])
    p = 2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {
        "diff": observed,
        "ci_low": float(low),
        "ci_high": float(high),
        "p": float(min(p, 1.0)),
    }


# ---------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------
def fmt_pct(x):
    return f"{x:.1%}"


def fmt_or_na(x):
    return "n/a" if np.isnan(x) else fmt_pct(x)


def single_row(name: str, curve: pd.Series, activity, seeds="") -> dict:
    """A table row for one equity curve."""
    m = metrics(curve)
    trading = activity_stats(curve, activity)
    return {
        "strategy": name,
        "seeds": seeds,
        "Sharpe": f"{m['sharpe_ratio']:.2f}",
        "Sharpe range": "",
        "CAGR": fmt_pct(m["annual_return"]),
        "volatility": fmt_pct(m["annual_volatility"]),
        "max drawdown": fmt_pct(m["max_drawdown"]),
        "cumulative": fmt_pct(m["cumulative_return"]),
        "turnover/yr": fmt_or_na(trading["turnover"]),
        "avg cash": fmt_or_na(trading["cash_share"]),
    }


def main_table(
    arms: dict, baselines: dict, activity: dict, combined: dict
) -> pd.DataFrame:
    """
    One row per strategy, PPO arms pooled over seeds.

    Each arm's seeds appear twice: as separate agents, mean ± standard
    error, which shows how much one training run owes to luck; and as
    one combined book, which is what would actually be run.

    :param activity: (dict) baseline name -> traded_value and cash frame
    :param combined: (dict) arm label -> (equity, activity) from combine
    """
    rows = []
    for label, arm in arms.items():
        p = pooled(arm["curves"])
        logged = [
            activity_stats(arm["curves"][t], a)
            for t, a in arm["activity"].items()
            if a is not None
        ]
        trading = (
            pd.DataFrame(logged).mean().to_dict()
            if logged
            else {"turnover": np.nan, "cash_share": np.nan}
        )
        sharpe = f"{p['sharpe_ratio']:.2f}"
        if p["n"] > 1:
            sharpe += f" ± {p['sharpe_se']:.2f}"
        rows.append(
            {
                "strategy": label,
                "seeds": p["n"],
                "Sharpe": sharpe,
                "Sharpe range": f"{p['sharpe_min']:.2f} to "
                f"{p['sharpe_max']:.2f}",
                "CAGR": fmt_pct(p["annual_return"]),
                "volatility": fmt_pct(p["annual_volatility"]),
                "max drawdown": fmt_pct(p["max_drawdown"]),
                "cumulative": fmt_pct(p["cumulative_return"]),
                "turnover/yr": fmt_or_na(trading["turnover"]),
                "avg cash": fmt_or_na(trading["cash_share"]),
            }
        )
        if label in combined:
            equity, log = combined[label]
            rows.append(single_row(f"{label}, combined", equity, log, "all"))
    for name, curve in baselines.items():
        rows.append(single_row(name, curve, activity.get(name)))
    return pd.DataFrame(rows)


def year_tables(arms: dict, baselines: dict, combined: dict) -> tuple:
    """
    Per-year Sharpe and max drawdown.

    PPO arms are averaged over seeds, and each combined book follows
    its arm.
    """
    sharpe, drawdown, sessions = {}, {}, None
    for label, arm in arms.items():
        per_seed = [yearly(c) for c in arm["curves"].values()]
        mean = sum(per_seed) / len(per_seed)
        sharpe[label] = mean["sharpe_ratio"]
        drawdown[label] = mean["max_drawdown"]
        sessions = per_seed[0]["sessions"]
        if label in combined:
            y = yearly(combined[label][0])
            sharpe[f"{label}, combined"] = y["sharpe_ratio"]
            drawdown[f"{label}, combined"] = y["max_drawdown"]
    for name in core(baselines) + [
        f"{n} +gate" for n in ("1/N buy-hold", "min-variance")
    ]:
        y = yearly(baselines[name])
        sharpe[name] = y["sharpe_ratio"]
        drawdown[name] = y["max_drawdown"]
        sessions = y["sessions"]

    def label_years(frame):
        frame.index = [
            f"{y} ({int(sessions[y])}d)" if sessions[y] < 200 else str(y)
            for y in frame.index
        ]
        return frame

    return (
        label_years(pd.DataFrame(sharpe).T.T),
        label_years(pd.DataFrame(drawdown).T.T),
    )


def significance_table(
    arms: dict, baselines: dict, combined: dict
) -> pd.DataFrame:
    """
    Bootstrap tests of the Sharpe differences that matter.

    Each PPO seed is tested separately against each core baseline, and
    the result summarised as how many seeds differ significantly. The
    combined book is one strategy, so it gets one test per baseline,
    like the baselines themselves.
    """
    rows = []
    for label, arm in arms.items():
        for name in ("1/N buy-hold", "min-variance", "1/N buy-hold +gate"):
            tests = [
                bootstrap_sharpe_diff(c, baselines[name])
                for c in arm["curves"].values()
            ]
            diffs = [t["diff"] for t in tests]
            ps = [t["p"] for t in tests]
            hits = sum(p < SIGNIFICANCE for p in ps)
            rows.append(
                {
                    "comparison": f"{label} vs {name}",
                    "Sharpe diff": f"{np.mean(diffs):+.2f}",
                    "p (per seed)": f"{min(ps):.2f} to {max(ps):.2f}",
                    "significant": f"{hits}/{len(ps)} seeds",
                }
            )
        if label in combined:
            for name in ("1/N buy-hold", "min-variance"):
                t = bootstrap_sharpe_diff(combined[label][0], baselines[name])
                rows.append(
                    {
                        "comparison": f"{label}, combined vs {name}",
                        "Sharpe diff": f"{t['diff']:+.2f}",
                        "p (per seed)": f"{t['p']:.2f}",
                        "significant": (
                            "yes" if t["p"] < SIGNIFICANCE else "no"
                        ),
                    }
                )

    for a, b in (("min-variance", "1/N buy-hold"),):
        t = bootstrap_sharpe_diff(baselines[a], baselines[b])
        rows.append(
            {
                "comparison": f"{a} vs {b}",
                "Sharpe diff": f"{t['diff']:+.2f}",
                "p (per seed)": f"{t['p']:.2f}",
                "significant": "yes" if t["p"] < SIGNIFICANCE else "no",
            }
        )
    return pd.DataFrame(rows)


def to_markdown(frame: pd.DataFrame, index: bool = False) -> str:
    """Plain markdown table, without needing the tabulate package."""
    if index:
        frame = frame.reset_index().rename(columns={"index": ""})
    cols = [str(c) for c in frame.columns]
    lines = [
        "| " + " | ".join(cols) + " |",
        "|" + "|".join("---" for _ in cols) + "|",
    ]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------
def style(ax):
    """Recessive chrome: hairline grid, muted axes, no box."""
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_MUTED, labelsize=9, length=0)
    ax.yaxis.label.set_color(INK_SECONDARY)
    ax.xaxis.label.set_color(INK_SECONDARY)


def colour(name):
    if name.startswith(VOL_MATCHED):
        return COLOURS[VOL_MATCHED]
    return COLOURS.get(name.split(" [")[0], INK_MUTED)


def label_line_ends(ax, ends: list, min_gap: float):
    """
    Direct labels at the right end of each line, nudged apart.

    :param ends: (list) (y, text, colour) per line
    :param min_gap: (float) smallest vertical spacing, in data units
    """
    placed = []
    for y, text, _ in sorted(ends):
        if placed and y - placed[-1] < min_gap:
            y = placed[-1] + min_gap
        placed.append(y)
        ax.annotate(
            text,
            xy=(1.0, y),
            xycoords=("axes fraction", "data"),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK_SECONDARY,
        )


def plot_equity(arms, baselines, path, title):
    """Growth and drawdown; PPO as the seed mean with its min-max band."""
    fig, (top, bottom) = plt.subplots(
        2,
        1,
        figsize=(12, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
        facecolor=SURFACE,
    )
    ends = []

    for label, arm in arms.items():
        growth = (
            pd.DataFrame(
                {
                    t: c / settings.INITIAL_CAPITAL - 1.0
                    for t, c in arm["curves"].items()
                }
            )
            * 100.0
        )
        # The mean of the seeds' curves is the combined book, so the
        # drawdown drawn is that book's, not an average of drawdowns.
        book = combine(arm)[0]
        dd = (book / book.cummax() - 1.0) * 100.0
        c = colour(label)
        n = growth.shape[1]
        name = f"{label}, {n} seeds combined" if n > 1 else label
        top.fill_between(
            growth.index,
            growth.min(axis=1),
            growth.max(axis=1),
            color=c,
            alpha=0.15,
            linewidth=0,
        )
        top.plot(
            growth.index,
            growth.mean(axis=1),
            color=c,
            linewidth=1.6,
            label=name,
        )
        bottom.plot(dd.index, dd, color=c, linewidth=1.6)
        ends.append((growth.mean(axis=1).iloc[-1], label, c))

    for name in core(baselines):
        curve = baselines[name]
        c = colour(name)
        growth = (curve / settings.INITIAL_CAPITAL - 1.0) * 100.0
        top.plot(curve.index, growth, color=c, linewidth=1.6, label=name)
        bottom.plot(
            curve.index,
            (curve / curve.cummax() - 1.0) * 100.0,
            color=c,
            linewidth=1.6,
        )
        ends.append((growth.iloc[-1], name, c))

    for ax in (top, bottom):
        style(ax)
    top.axhline(0.0, color=AXIS, linewidth=0.8)
    top.set_ylabel("cumulative return (%)")
    bottom.set_ylabel("drawdown (%)")
    top.set_title(title, loc="left", color=INK, fontsize=12)
    top.legend(
        loc="upper left", frameon=False, fontsize=9, labelcolor=INK_SECONDARY
    )
    span = top.get_ylim()[1] - top.get_ylim()[0]
    if len(ends) <= 4:
        label_line_ends(top, ends, span * 0.04)

    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor=SURFACE)
    plt.close(fig)


def plot_years(sharpe: pd.DataFrame, path, title):
    """Grouped bars of Sharpe per year, core strategies only."""
    names = [
        c for c in sharpe.columns if "+gate" not in c and "combined" not in c
    ]
    fig, ax = plt.subplots(figsize=(12, 5), facecolor=SURFACE)
    n = len(names)
    width = 0.8 / n
    x = np.arange(len(sharpe.index))

    for i, name in enumerate(names):
        ax.bar(
            x + (i - (n - 1) / 2) * width,
            sharpe[name].to_numpy(),
            width=width,
            color=colour(name),
            edgecolor=SURFACE,  # the 2px surface gap between bars
            linewidth=1.5,
            label=name,
        )

    style(ax)
    ax.axhline(0.0, color=AXIS, linewidth=0.8)
    ax.set_xticks(x, sharpe.index)
    ax.set_ylabel("Sharpe ratio")
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.legend(
        frameon=False,
        fontsize=9,
        labelcolor=INK_SECONDARY,
        ncol=min(n, 5),
        loc="upper left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor=SURFACE)
    plt.close(fig)


def plot_seeds(arms, baselines, path, title):
    """Each seed's Sharpe as a dot, baselines as reference lines."""
    labels = list(arms)
    fig, ax = plt.subplots(
        figsize=(max(9, 1.6 * len(labels) + 3), 5.5), facecolor=SURFACE
    )

    for i, label in enumerate(labels):
        values = [
            metrics(c)["sharpe_ratio"] for c in arms[label]["curves"].values()
        ]
        jitter = (
            np.linspace(-0.08, 0.08, len(values)) if len(values) > 1 else [0]
        )
        ax.scatter(
            i + np.asarray(jitter),
            values,
            s=64,
            color=colour(label),
            edgecolor=SURFACE,
            linewidth=2,
            zorder=3,
        )
        ax.hlines(
            np.mean(values), i - 0.2, i + 0.2, color=INK, linewidth=2, zorder=4
        )
        ax.annotate(
            f"mean {np.mean(values):.2f}",
            xy=(i + 0.2, np.mean(values)),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK,
        )
        if len(values) > 1:
            together = metrics(combine(arms[label])[0])["sharpe_ratio"]
            ax.scatter(
                [i - 0.3],
                [together],
                s=90,
                marker="D",
                color=colour(label),
                edgecolor=INK,
                linewidth=1.2,
                zorder=4,
            )
            if len(labels) > 4:
                continue  # the diamond alone; labels would collide
            ax.annotate(
                f"combined {together:.2f}",
                xy=(i - 0.3, together),
                xytext=(-8, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=9,
                color=INK,
            )

    ends = []
    for name in core(baselines):
        value = metrics(baselines[name])["sharpe_ratio"]
        ax.axhline(
            value,
            color=colour(name),
            linewidth=1.6,
            linestyle=(0, (4, 3)),
            zorder=2,
        )
        ends.append((value, f"{name} {value:.2f}", colour(name)))

    style(ax)
    ax.set_xlim(-1.1, len(labels) - 0.4)
    ax.set_xticks(
        range(len(labels)),
        [label.replace("PPO, ", "").replace(", ", "\n") for label in labels],
    )
    ax.set_ylabel("Sharpe ratio")
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    label_line_ends(ax, ends, span * 0.05)
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor=SURFACE)
    plt.close(fig)


# ---------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare PPO configurations with the baselines."
    )
    parser.add_argument(
        "--phase",
        choices=sorted(rl_config.PHASES),
        default=rl_config.DEFAULT_PHASE,
    )
    parser.add_argument(
        "--reward",
        nargs="+",
        choices=["absolute", "excess", "risk", "all"],
        default=None,
        help=(
            "reward modes to include (default: the configured one, or "
            "every mode when --tags is given)"
        ),
    )
    parser.add_argument(
        "--tags",
        nargs="+",
        default=None,
        help="include only runs whose tag starts with one of these",
    )
    args = parser.parse_args(argv)
    if args.reward is None:
        rewards = None if args.tags else [rl_config.REWARD_MODE]
    else:
        rewards = None if "all" in args.reward else args.reward

    arms = load_arms(args.phase, rewards, args.tags)
    if not arms:
        raise SystemExit(f"No finished runs for phase '{args.phase}'.")

    windows = {
        tuple(c.index) for arm in arms.values() for c in arm["curves"].values()
    }
    if len(windows) != 1:
        raise SystemExit("Runs in this phase traded different windows.")
    first = next(iter(arms.values()))
    window = next(iter(first["curves"].values())).index

    prices = load_close_prices()
    activity = build_baselines(prices, window, detail=True)
    flagged, threshold = gate_mask(window)
    gated = build_baselines(prices, window, in_cash=flagged, detail=True)
    activity.update({f"{n} +gate": f for n, f in gated.items()})
    baselines = {n: f["equity"] for n, f in activity.items()}

    # One volatility-matched 1/N per arm quieter than 1/N itself. An
    # arm more volatile than fully invested 1/N could only be matched
    # with leverage, which no strategy here is allowed.
    full = activity["1/N buy-hold"]
    full_vol = metrics(full["equity"])["annual_volatility"]
    quieter = {
        label: pooled(arm["curves"])["annual_volatility"]
        for label, arm in arms.items()
    }
    matchable = {k: v for k, v in quieter.items() if v < full_vol}
    match_notes = []
    for label, target_vol in matchable.items():
        name = (
            VOL_MATCHED if len(matchable) == 1 else f"{VOL_MATCHED} ({label})"
        )
        matched, fraction = volatility_matched(full["equity"], target_vol)
        baselines[name] = matched
        capital = settings.INITIAL_CAPITAL
        activity[name] = pd.DataFrame(
            {
                "traded_value": fraction * full["traded_value"],
                "cash": fraction * full["cash"] + (1.0 - fraction) * capital,
            }
        )
        match_notes.append(
            f"{name}: {fraction:.0%} in 1/N buy-hold, the rest cash, "
            f"matching {label}'s {target_vol:.1%} volatility. A "
            f"diagnostic chosen with hindsight, not a strategy."
        )
    for label in quieter.keys() - matchable.keys():
        match_notes.append(
            f"{label}: volatility {quieter[label]:.1%} exceeds fully "
            f"invested 1/N's {full_vol:.1%}; matching it would need "
            f"leverage, so it has no vol-matched baseline."
        )

    combined = {
        label: combine(arm)
        for label, arm in arms.items()
        if len(arm["curves"]) > 1
    }
    table = main_table(arms, baselines, activity, combined)
    sharpe_years, dd_years = year_tables(arms, baselines, combined)
    tests = significance_table(arms, baselines, combined)

    header = (
        f"phase {args.phase}: {window[0].date()} -> {window[-1].date()} "
        f"({len(window)} sessions)"
    )
    notes = [
        "PPO rows: mean over seeds, Sharpe ± standard error.",
        "combined: every seed of an arm run at once, capital split "
        "equally; one strategy, so no ±. Its turnover is an upper bound, "
        "as trades between the agents are not netted.",
        f"+gate: in cash on the {int(flagged.sum())} sessions turbulence "
        f"exceeded {threshold:.1f}, the agent's own threshold.",
        *match_notes,
        "turnover/yr: one-way, initial purchase included; n/a for runs "
        "made before turnover was logged.",
        f"p: circular block bootstrap ({BOOTSTRAP_BLOCK}-day blocks, "
        f"{BOOTSTRAP_SAMPLES} resamples) of the Sharpe difference.",
    ]

    sharpe_fmt = sharpe_years.map(lambda v: f"{v:.2f}")
    dd_fmt = dd_years.map(fmt_pct)

    print(header + "\n")
    print(table.to_string(index=False))
    print("\nSharpe by year")
    print(sharpe_fmt.to_string())
    print("\nmax drawdown by year")
    print(dd_fmt.to_string())
    print("\nSharpe differences")
    print(tests.to_string(index=False))
    print("\n" + "\n".join(notes))

    os.makedirs(rl_config.RESULTS_DIR, exist_ok=True)
    stem = os.path.join(rl_config.RESULTS_DIR, f"compare_{args.phase}")
    report = "\n\n".join(
        [
            f"# Comparison, {header}",
            to_markdown(table),
            "## Sharpe by year",
            to_markdown(sharpe_fmt, index=True),
            "## Max drawdown by year",
            to_markdown(dd_fmt, index=True),
            "## Sharpe differences",
            to_markdown(tests),
            "\n".join(f"- {n}" for n in notes),
        ]
    )
    with open(f"{stem}.md", "w") as handle:
        handle.write(report + "\n")

    plotted = choose_plotted(arms)
    for slot, label in enumerate(
        sorted(label for label in plotted if label not in COLOURS)
    ):
        COLOURS[label] = FREE_COLOURS[slot]
    subset = "" if len(plotted) == len(arms) else ", leading configurations"

    span = f"{window[0].year}-{window[-1].year}"
    plot_equity(
        {label: arms[label] for label in plotted},
        baselines,
        f"{stem}_equity.png",
        f"Growth and drawdown, {args.phase} {span}{subset}",
    )
    plot_years(
        sharpe_years[
            plotted + [c for c in sharpe_years.columns if c not in arms]
        ],
        f"{stem}_years.png",
        f"Sharpe ratio by year, {args.phase}{subset}",
    )
    plot_seeds(
        arms,
        baselines,
        f"{stem}_seeds.png",
        f"PPO Sharpe by seed against the baselines, {args.phase}",
    )
    print(f"\nreport  -> {stem}.md")
    print(f"figures -> {stem}_equity.png, _years.png, _seeds.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
