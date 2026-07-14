"""Run the autonomous reward-design experiment loop (Milestone 4).

Bounded, unattended session: propose -> train -> evaluate -> decide -> log,
starting from the frozen cubed incumbent in results/baselines.json. Halts on
whichever comes first: wall-clock ceiling, variant ceiling, total-timestep
ceiling, patience-based convergence, or the kill-switch file (touch STOP).

Usage:
    python scripts/run_loop.py                       # full medium-budget session
    python scripts/run_loop.py --timesteps-per-variant 8192 --max-variants 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# W&B offline by default: no credentials, nothing leaves the machine.
os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("WANDB_SILENT", "true")

from rltetris.budget import Budget
from rltetris.loop import ExperimentLoop
from rltetris.registry import RunRegistry


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timesteps-per-variant", type=int, default=50000)
    ap.add_argument("--max-variants", type=int, default=20)
    ap.add_argument("--max-hours", type=float, default=6.0)
    ap.add_argument("--max-total-timesteps", type=int, default=1_000_000)
    ap.add_argument("--per-variant-timeout-mins", type=float, default=20.0)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs-root", type=str, default="runs")
    ap.add_argument("--registry", type=str, default="results/registry.jsonl")
    ap.add_argument("--baselines", type=str, default="results/baselines.json")
    ap.add_argument("--kill-switch", type=str, default="STOP")
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    if args.no_wandb:
        os.environ["WANDB_MODE"] = "disabled"

    budget = Budget(
        max_wallclock_s=args.max_hours * 3600,
        max_variants=args.max_variants,
        max_total_timesteps=args.max_total_timesteps,
        per_variant_timeout_s=args.per_variant_timeout_mins * 60,
        kill_switch_path=args.kill_switch,
    )

    loop = ExperimentLoop(
        budget=budget,
        registry=RunRegistry(args.registry),
        timesteps_per_variant=args.timesteps_per_variant,
        train_seed=args.seed,
        runs_root=args.runs_root,
        patience=args.patience,
        sigma=args.sigma,
        baselines_path=args.baselines,
    )

    summary = loop.run()
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
