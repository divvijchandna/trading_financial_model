"""
Records what every run was configured with, and what it produced.

A result is only interpretable next to the settings that produced it.
Two runs differing in the moving-average window, the transaction cost,
the universe, or the random seed are not comparable, and after a dozen
experiments nobody remembers which was which. Every run therefore writes
a manifest capturing the full configuration, the exact data it read, the
library versions, and its results.

Configuration is collected by INTROSPECTION rather than from a hand
written list: every upper-case module-level name in the config modules
is captured automatically. Adding a new constant anywhere in
data_pipeline.config, settings, or rl.config means it starts being
recorded with no change here - which is the only way this stays honest,
since a hand-maintained list silently rots the moment someone forgets to
update it.

Two files are kept:

    rl/results/runs/<tag>.json    full manifest per run, everything
    rl/results/runs/index.csv     one row per run, rebuilt from the JSONs

The JSON manifests are the record; the index is derived from them and
regenerated whenever a run is saved, so a column added here appears for
old runs too.

Runs sharing a configuration are grouped by a CONFIG ID - a hash of
every recorded constant except the seed - so a seed sweep summarises
itself without relying on tag names. The ID only sees constants: a
behavioural change made in code should come with a config switch (as
REWARD_MODE does), or runs before and after it will share an ID.

Read the index and the per-configuration summary with:

    python -m rl.manifest
"""

import glob
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import settings
from data_pipeline import config as data_config
from data_pipeline.modules import preprocessor
from rl import config as rl_config

RUNS_DIR = os.path.join(rl_config.RESULTS_DIR, "runs")
INDEX_FILE = os.path.join(RUNS_DIR, "index.csv")

# Columns surfaced in the comparison index. The manifests hold
# everything; these are the knobs most often varied between runs.
INDEX_FIELDS = [
    "tag",
    "config_id",
    "phase",
    "finished_at",
    "seed",
    "smoke",
    "reward_mode",
    "timesteps_initial",
    "timesteps_retrain",
    "total_timesteps",
    "train_end",
    "trade_start",
    "trade_end",
    "indicators",
    "ma_fast",
    "ma_slow",
    "rsi_window",
    "cci_window",
    "adx_window",
    "turbulence_gate",
    "turbulence_quantile",
    "turbulence_threshold",
    "action_mode",
    "tilt_strength",
    "risk_aversion",
    "feature_set",
    "max_trade_fraction",
    "transaction_cost_pct",
    "risk_free_rate",
    "n_tickers",
    "data_fingerprint",
    "git_commit",
    "cumulative_return",
    "annual_return",
    "annual_volatility",
    "sharpe_ratio",
    "sharpe_1n_buyhold",
    "sharpe_vs_1n",
    "max_drawdown",
    "gated_days",
    "duration_sec",
]

# The baseline the agent has to beat, as named by rl.evaluate.
REFERENCE_BASELINE = "1/N buy-hold"

# Left out of the config ID: the seed is what a sweep varies, the
# default phase is overridden by the recorded one, and paths say where
# files live, not what was computed.
_ID_EXCLUDED = {"SEED", "DEFAULT_PHASE"}
_ID_EXCLUDED_SUFFIXES = ("_DIR", "_ROOT", "_FILE")

# Settings added after runs already existed, with the value that
# reproduces the old behaviour. At that value they are left out of the
# ID, so a run under the old behaviour keeps the ID it always had and
# still pools with its earlier repeats.
_ID_LEGACY_DEFAULTS = {"ACTION_MODE": "trade", "FEATURE_SET": "basic"}

# Settings that only matter under a given mode, left out otherwise:
# changing k cannot change a run that does not tilt.
_ID_ONLY_WHEN = {
    "TILT_STRENGTH": ("ACTION_MODE", "tilt"),
    "TILT_NO_TRADE_BAND": ("ACTION_MODE", "tilt"),
    "RISK_AVERSION": ("REWARD_MODE", "risk"),
    "RISK_REWARD_SCALING": ("REWARD_MODE", "risk"),
}


def _jsonable(value):
    """
    Coerce a config value into something JSON can hold.

    :param value: (any) the value to convert
    :return: (any) a JSON-serialisable equivalent, or None if unsupported
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if hasattr(value, "__fspath__"):
        return str(value)
    return None


def module_constants(module) -> dict:
    """
    Every upper-case module-level constant, as JSON-ready values.

    Introspection rather than enumeration: a constant added to a config
    module later is captured without touching this file.

    :param module: (module) the module to scan
    :return: (dict) constant name -> value
    """
    out = {}
    for name in dir(module):
        if name.startswith("_") or not name.isupper():
            continue
        value = _jsonable(getattr(module, name))
        if value is not None:
            out[name] = value
    return out


def data_fingerprint() -> str:
    """
    Hash of the processed feature table.

    The single most important thing to record. Prices are re-adjusted
    whenever a dividend or split goes ex, so the same pipeline run at two
    different times produces different numbers. Without this there is no
    way to tell whether two runs read the same data.

    :return: (str) short digest, or "missing" when the file is absent
    """
    path = data_config.FEATURES_FILE
    if not os.path.exists(path):
        return "missing"

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def git_state() -> dict:
    """
    Which commit produced this run, and whether the tree was dirty.

    :return: (dict) commit hash and dirty flag, empty when not a repo
    """

    def run(*args):
        return subprocess.run(
            args, capture_output=True, text=True, timeout=10
        ).stdout.strip()

    try:
        commit = run("git", "rev-parse", "--short", "HEAD")
        dirty = bool(run("git", "status", "--porcelain"))
        return {"commit": commit or "unknown", "dirty": dirty}
    except Exception:  # noqa: BLE001
        return {}


def library_versions() -> dict:
    """
    Versions of everything that can move a number.

    :return: (dict) package name -> version string
    """
    out = {"python": sys.version.split()[0]}
    for name in (
        "stable_baselines3",
        "torch",
        "gymnasium",
        "numpy",
        "pandas",
        "scipy",
        "ta",
    ):
        try:
            module = __import__(name)
            out[name] = getattr(module, "__version__", "unknown")
        except ImportError:
            out[name] = "absent"
    return out


def collect(tag: str, seed: int, extra: dict = None) -> dict:
    """
    Assemble the full configuration for a run, before it starts.

    :param tag: (str) run label
    :param seed: (int) seed actually used, which may override the config
    :param extra: (dict) anything else worth recording, such as the
        computed turbulence threshold
    :return: (dict) the manifest, without results
    """
    return {
        "tag": tag,
        "seed": seed,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": {
            "fingerprint": data_fingerprint(),
            "features_file": str(data_config.FEATURES_FILE),
            "indicators": list(preprocessor.INDICATORS),
            "feature_columns": list(preprocessor.FEATURE_COLUMNS),
        },
        "data_config": module_constants(data_config),
        "settings": module_constants(settings),
        "rl_config": module_constants(rl_config),
        "runtime": extra or {},
        "git": git_state(),
        "libraries": library_versions(),
    }


def save(manifest: dict, results: dict = None) -> str:
    """
    Write the manifest and append a row to the comparison index.

    :param manifest: (dict) what collect() produced
    :param results: (dict) metrics and run outcomes to attach
    :return: (str) path to the manifest that was written
    """
    manifest = dict(manifest)
    manifest["results"] = results or {}
    manifest["finished_at"] = datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    )

    os.makedirs(RUNS_DIR, exist_ok=True)
    path = os.path.join(RUNS_DIR, f"{manifest['tag']}.json")
    with open(path, "w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)

    rebuild_index()
    return path


def phase_of(manifest: dict) -> str:
    """
    Which phase a run traded.

    Runs from before the validate/test split record no phase. They
    trained to TRAIN_END and traded everything after it, which is
    matched against the current phase definitions.

    :param manifest: (dict) a run manifest
    :return: (str) phase name, or None when it cannot be determined
    """
    runtime = manifest.get("runtime", {})
    if "phase" in runtime:
        return runtime["phase"]

    legacy_end = manifest.get("rl_config", {}).get("TRAIN_END")
    for name, window in rl_config.PHASES.items():
        if window["train_end"] == legacy_end and window["trade_end"] is None:
            return name
    return None


def reward_mode_of(manifest: dict) -> str:
    """
    Which reward a run was trained on.

    REWARD_MODE was introduced together with the excess reward. A run
    recorded without it predates that change, when the absolute reward
    was the only one.

    :param manifest: (dict) a run manifest
    :return: (str) "excess" or "absolute"
    """
    return manifest.get("rl_config", {}).get("REWARD_MODE", "absolute")


def action_mode_of(manifest: dict) -> str:
    """
    Which action scheme a run used.

    ACTION_MODE was introduced with the tilt scheme; a run recorded
    without it used trades, the only scheme before then.

    :param manifest: (dict) a run manifest
    :return: (str) "trade" or "tilt"
    """
    return manifest.get("rl_config", {}).get("ACTION_MODE", "trade")


def config_id(manifest: dict) -> str:
    """
    Hash of everything that should make two runs differ, bar the seed.

    Runs with the same ID are repeats of one configuration and can be
    pooled into a mean and spread.

    :param manifest: (dict) a run manifest
    :return: (str) short digest
    """

    def keep(section):
        values = manifest.get(section, {})
        out = {}
        for k, v in values.items():
            if k in _ID_EXCLUDED or k.endswith(_ID_EXCLUDED_SUFFIXES):
                continue
            if k in _ID_LEGACY_DEFAULTS and v == _ID_LEGACY_DEFAULTS[k]:
                continue
            if k in _ID_ONLY_WHEN:
                switch, needed = _ID_ONLY_WHEN[k]
                current = values.get(switch, _ID_LEGACY_DEFAULTS.get(switch))
                if current != needed:
                    continue
            out[k] = v
        return out

    runtime = manifest.get("runtime", {})
    payload = {
        "data": manifest.get("data", {}).get("fingerprint"),
        "data_config": keep("data_config"),
        "settings": keep("settings"),
        "rl_config": keep("rl_config"),
        "phase": phase_of(manifest),
        "timesteps": [
            runtime.get("timesteps_initial"),
            runtime.get("timesteps_retrain"),
        ],
    }
    blob = json.dumps(payload, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:8]


def rebuild_index() -> pd.DataFrame:
    """
    Regenerate the comparison index from every manifest on disk.

    :return: (df) the index, one row per run
    """
    rows = []
    for path in sorted(glob.glob(os.path.join(RUNS_DIR, "*.json"))):
        with open(path) as handle:
            rows.append(_index_row(json.load(handle)))

    frame = pd.DataFrame(rows, columns=INDEX_FIELDS)
    frame = frame.sort_values("finished_at", ignore_index=True)
    os.makedirs(RUNS_DIR, exist_ok=True)
    frame.to_csv(INDEX_FILE, index=False)
    return frame


def _index_row(manifest: dict) -> dict:
    """
    Flatten one manifest into its index row.

    :param manifest: (dict) the completed manifest
    :return: (dict) column -> value
    """
    data = manifest.get("data_config", {})
    rl = manifest.get("rl_config", {})
    setts = manifest.get("settings", {})
    res = manifest.get("results", {})
    runtime = manifest.get("runtime", {})

    row = {
        "tag": manifest["tag"],
        "config_id": config_id(manifest),
        "phase": phase_of(manifest),
        "finished_at": manifest.get("finished_at"),
        "seed": manifest["seed"],
        "smoke": bool(runtime.get("smoke", False)),
        "reward_mode": reward_mode_of(manifest),
        "timesteps_initial": runtime.get(
            "timesteps_initial", rl.get("TIMESTEPS_INITIAL")
        ),
        "timesteps_retrain": runtime.get(
            "timesteps_retrain", rl.get("TIMESTEPS_RETRAIN")
        ),
        "total_timesteps": runtime.get("total_timesteps"),
        "train_end": runtime.get("train_end", rl.get("TRAIN_END")),
        "trade_start": runtime.get("trade_start", rl.get("TRADE_START")),
        "trade_end": runtime.get("trade_end"),
        "indicators": "|".join(manifest.get("data", {}).get("indicators", [])),
        "ma_fast": data.get("MA_FAST_WINDOW"),
        "ma_slow": data.get("MA_SLOW_WINDOW"),
        "rsi_window": data.get("RSI_WINDOW"),
        "cci_window": data.get("CCI_WINDOW"),
        "adx_window": data.get("ADX_WINDOW"),
        "turbulence_gate": rl.get("TURBULENCE_GATE"),
        "turbulence_quantile": rl.get("TURBULENCE_QUANTILE"),
        "turbulence_threshold": runtime.get("turbulence_threshold"),
        "action_mode": action_mode_of(manifest),
        "tilt_strength": (
            rl.get("TILT_STRENGTH")
            if action_mode_of(manifest) == "tilt"
            else None
        ),
        "risk_aversion": (
            rl.get("RISK_AVERSION")
            if reward_mode_of(manifest) == "risk"
            else None
        ),
        "feature_set": rl.get("FEATURE_SET", "basic"),
        "max_trade_fraction": rl.get("MAX_TRADE_FRACTION"),
        "transaction_cost_pct": setts.get("TRANSACTION_COST_PCT"),
        "risk_free_rate": setts.get("RISK_FREE_RATE"),
        "n_tickers": len(data.get("SENSEX_TICKERS", [])),
        "data_fingerprint": manifest.get("data", {}).get("fingerprint"),
        "git_commit": manifest.get("git", {}).get("commit"),
        "duration_sec": runtime.get("duration_sec"),
    }
    for key in (
        "cumulative_return",
        "annual_return",
        "annual_volatility",
        "sharpe_ratio",
        "max_drawdown",
        "gated_days",
    ):
        row[key] = res.get(key)

    reference = res.get("baselines", {}).get(REFERENCE_BASELINE, {})
    row["sharpe_1n_buyhold"] = reference.get("sharpe_ratio")
    if row["sharpe_ratio"] is not None and row["sharpe_1n_buyhold"]:
        row["sharpe_vs_1n"] = row["sharpe_ratio"] - row["sharpe_1n_buyhold"]
    return row


def attach_results(tag: str, results: dict) -> None:
    """
    Add evaluation metrics to an existing run's manifest.

    Lets rl.evaluate record its scoring against a run that rl.train_ppo
    wrote earlier.

    :param tag: (str) run label
    :param results: (dict) metrics to merge in
    """
    path = os.path.join(RUNS_DIR, f"{tag}.json")
    if not os.path.exists(path):
        return

    with open(path) as handle:
        manifest = json.load(handle)

    manifest.setdefault("results", {}).update(results)
    with open(path, "w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    rebuild_index()


def summarise(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Pool evaluated, non-smoke runs by configuration.

    A single run is one draw from a noisy process - identical settings
    have produced Sharpe ratios from -0.02 to 0.35 on different seeds -
    so configurations are compared on the mean across seeds, with the
    standard error saying how far that mean can be trusted.

    :param frame: (df) the run index
    :return: (df) one row per configuration
    """
    runs = frame[~frame["smoke"].astype(bool) & frame["sharpe_ratio"].notna()]
    if runs.empty:
        return pd.DataFrame()

    def pool(group):
        sharpe = group["sharpe_ratio"]
        n = group["seed"].nunique()
        sd = sharpe.std(ddof=1) if n > 1 else np.nan
        return pd.Series(
            {
                "phase": group["phase"].iloc[0],
                "reward": group["reward_mode"].iloc[0],
                "gate": group["turbulence_gate"].iloc[0],
                "action": group["action_mode"].iloc[0],
                "k": group["tilt_strength"].iloc[0],
                "lambda": group["risk_aversion"].iloc[0],
                "features": group["feature_set"].iloc[0],
                "steps": group["total_timesteps"].iloc[0],
                "seeds": n,
                "sharpe_mean": sharpe.mean(),
                "sharpe_sd": sd,
                "sharpe_se": sd / np.sqrt(n) if n > 1 else np.nan,
                "sharpe_min": sharpe.min(),
                "sharpe_max": sharpe.max(),
                "1/N_sharpe": group["sharpe_1n_buyhold"].iloc[0],
                "vs_1/N": group["sharpe_vs_1n"].mean(),
                "cum_return": group["cumulative_return"].mean(),
                "max_dd": group["max_drawdown"].mean(),
                "tags": ",".join(group["tag"]),
            }
        )

    return (
        runs.groupby("config_id", sort=False)[runs.columns.tolist()]
        .apply(pool)
        .reset_index()
    )


def main() -> int:
    """Print the run index and the per-configuration summary."""
    if not glob.glob(os.path.join(RUNS_DIR, "*.json")):
        print(f"No runs recorded yet (nothing in {RUNS_DIR}).")
        return 0

    frame = rebuild_index()
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 250)

    compact = [
        "tag",
        "config_id",
        "phase",
        "reward_mode",
        "seed",
        "turbulence_gate",
        "action_mode",
        "feature_set",
        "sharpe_ratio",
        "sharpe_vs_1n",
        "cumulative_return",
        "max_drawdown",
        "gated_days",
    ]
    print(f"{len(frame)} run(s) in {INDEX_FILE}\n")
    print(frame[compact].to_string(index=False, float_format="%.3f"))

    summary = summarise(frame)
    if not summary.empty:
        print("\nby configuration (evaluated, non-smoke runs)\n")
        print(summary.to_string(index=False, float_format="%.3f"))
        print(
            "\nTwo configurations differ convincingly only when their "
            "Sharpe means are\nfurther apart than about twice the combined "
            "standard error, sqrt(se1^2 + se2^2).\nCompare within a phase; "
            "validate and test trade different markets."
        )
    print(f"\nFull manifests in {RUNS_DIR}/<tag>.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
