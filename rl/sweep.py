"""
Test the three improvements on validate, separately and then together.

Run from the repo root:

    python -m rl.sweep                full sweep, five seeds, validate
    python -m rl.sweep --dry-run      print the plan, run nothing
    python -m rl.sweep --smoke        one seed, tiny budget, to check it

The changes, each behind its own setting:

    tilt       ACTION_MODE = "tilt"        actions tilt around 1/N
    risk       REWARD_MODE = "risk"        mean-variance reward
    relative   FEATURE_SET = "relative"    weights and ranked signals

Stage 1 runs each change alone against the control: the tilt at three
strengths k, the risk reward at three aversions λ, the relative
features once. The best k and λ - highest mean Sharpe over the seeds,
on validate - are then fixed, and stage 2 runs every combination of
two or three changes. The control is the gate-off configuration
already run as val_nogate0-4; its configuration ID is unchanged, so it
pools with nothing new and is not rerun.

Every run is a separate process, as in the shell loops before, and a
run whose evaluated manifest already exists is skipped - so an
interrupted sweep picks up where it stopped when started again.
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
import time

import numpy as np

from rl import config as rl_config
from rl import manifest

TILT_STRENGTHS = [0.25, 0.5, 0.75]
RISK_AVERSIONS = [1.0, 3.0, 10.0]

CONTROL_PREFIX = "val_nogate"


def single_changes() -> list:
    """Stage 1: (name, flags) for each change on its own."""
    runs = []
    for k in TILT_STRENGTHS:
        runs.append(
            (
                f"tilt{int(k * 100)}",
                ["--action-mode", "tilt", "--tilt-strength", str(k)],
            )
        )
    for lam in RISK_AVERSIONS:
        runs.append(
            (
                f"risk{lam:g}",
                ["--reward-mode", "risk", "--risk-aversion", str(lam)],
            )
        )
    runs.append(("relative", ["--feature-set", "relative"]))
    return runs


def combinations(k: float, lam: float) -> list:
    """Stage 2: (name, flags) for every pair and the triple."""
    parts = {
        "tilt": ["--action-mode", "tilt", "--tilt-strength", str(k)],
        "risk": ["--reward-mode", "risk", "--risk-aversion", str(lam)],
        "relative": ["--feature-set", "relative"],
    }
    runs = []
    for size in (2, 3):
        for combo in itertools.combinations(parts, size):
            flags = [f for name in combo for f in parts[name]]
            runs.append(("+".join(combo), flags))
    return runs


def tag_for(prefix: str, name: str, seed: int) -> str:
    return f"{prefix}{name.replace('+', '_').replace('.', 'p')}_{seed}"


def evaluated(tag: str) -> bool:
    """Whether a run has trained and been scored already."""
    path = os.path.join(manifest.RUNS_DIR, f"{tag}.json")
    if not os.path.exists(path):
        return False
    with open(path) as handle:
        return "sharpe_ratio" in json.load(handle).get("results", {})


def sharpe_of(tag: str) -> float:
    with open(os.path.join(manifest.RUNS_DIR, f"{tag}.json")) as handle:
        return json.load(handle)["results"]["sharpe_ratio"]


def run_one(tag: str, seed: int, flags: list, smoke: bool, dry: bool) -> None:
    """Train and evaluate one seed of one configuration."""
    if evaluated(tag):
        print(f"  {tag}: done already, skipped")
        return

    train = [sys.executable, "-m", "rl.train_ppo", "--seed", str(seed)]
    train += ["--tag", tag] + flags + (["--smoke"] if smoke else [])
    score = [sys.executable, "-m", "rl.evaluate", "--tag", tag]
    if dry:
        print("  " + " ".join(train[1:]))
        return

    started = time.time()
    log = os.path.join(rl_config.RESULTS_DIR, "sweep_runs.log")
    with open(log, "a") as handle:
        subprocess.run(train, check=True, stdout=handle, stderr=handle)
        subprocess.run(score, check=True, stdout=handle, stderr=handle)
    print(
        f"  {tag}: Sharpe {sharpe_of(tag):.2f} "
        f"({(time.time() - started) / 60:.1f} min)"
    )


def run_stage(runs, seeds, prefix, smoke, dry) -> None:
    for name, flags in runs:
        print(f"\n{name}  {' '.join(flags)}")
        for seed in seeds:
            run_one(tag_for(prefix, name, seed), seed, flags, smoke, dry)


def best(names: list, values: list, seeds, prefix) -> tuple:
    """
    The setting whose runs have the highest mean Sharpe.

    :return: (tuple) the chosen value, and a printable summary
    """
    means = []
    for name in names:
        tags = [tag_for(prefix, name, s) for s in seeds]
        means.append(np.mean([sharpe_of(t) for t in tags if evaluated(t)]))
    pick = int(np.nanargmax(means))
    summary = ", ".join(f"{n} {m:.2f}" for n, m in zip(names, means))
    return values[pick], summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate sweep of the tilt, risk and feature changes."
    )
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="one seed at a tiny budget, under separate tags",
    )
    parser.add_argument(
        "--stage",
        choices=["1", "2", "all"],
        default="all",
        help="run only stage 1, only stage 2, or both",
    )
    args = parser.parse_args(argv)

    seeds = range(1 if args.smoke else args.seeds)
    prefix = "smoke_sw_" if args.smoke else "sw_"
    stage1 = single_changes()

    total = len(stage1) + 4
    print(
        f"{total} configurations x {len(seeds)} seed(s) on validate; "
        f"control is {CONTROL_PREFIX}0-4"
    )

    if args.stage in ("1", "all"):
        print("\n=== stage 1: each change alone ===")
        run_stage(stage1, seeds, prefix, args.smoke, args.dry_run)

    if args.stage in ("2", "all"):
        if args.dry_run and args.stage == "all":
            k, lam = rl_config.TILT_STRENGTH, rl_config.RISK_AVERSION
            print(
                f"\n(dry run: stage 2 would use the best k and λ from "
                f"stage 1; shown with k={k}, λ={lam})"
            )
        else:
            k, k_note = best(
                [n for n, _ in stage1 if n.startswith("tilt")],
                TILT_STRENGTHS,
                seeds,
                prefix,
            )
            lam, lam_note = best(
                [n for n, _ in stage1 if n.startswith("risk")],
                RISK_AVERSIONS,
                seeds,
                prefix,
            )
            print(f"\nmean Sharpe by k: {k_note}  ->  k = {k}")
            print(f"mean Sharpe by λ: {lam_note}  ->  λ = {lam}")
        print("\n=== stage 2: changes together ===")
        run_stage(
            combinations(k, lam), seeds, prefix, args.smoke, args.dry_run
        )

    if not args.dry_run and not args.smoke:
        print("\n=== comparison ===\n")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "rl.compare",
                "--phase",
                "validate",
                "--tags",
                CONTROL_PREFIX,
                prefix,
            ],
            check=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
