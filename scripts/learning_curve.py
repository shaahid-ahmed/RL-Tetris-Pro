"""Learning-curve check for the enriched (overlap) env (PLAN_v2 M4-enrich.1).

Trains the cubed reward at increasing timestep budgets and evaluates honest
packing efficiency at each, to answer: are policies converged at 50k, or is the
whole comparison undertrained? Also establishes the enriched-env cubed baseline
(the old results/baselines.json is collision-free and no longer valid).

Usage: python scripts/learning_curve.py --budgets 25000 50000 100000
Writes results/learning_curve.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("WANDB_MODE", "disabled")

from rltetris.reward import CUBED_BASELINE
from rltetris.evaluate import evaluate, EvalProtocol
from rltetris.train import train_ppo, resolve_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", type=int, nargs="+", default=[25000, 50000, 100000])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/learning_curve.json")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    protocol = EvalProtocol()
    device = resolve_device()
    print(f"device={device} budgets={args.budgets} (enriched overlap env)", flush=True)

    curve = []
    for ts in args.budgets:
        t0 = time.time()
        model = train_ppo(CUBED_BASELINE, timesteps=ts, seed=args.seed)  # overlap env by default
        res = evaluate(model, CUBED_BASELINE, protocol, allow_overlap=True)
        row = {
            "timesteps": ts,
            "packing_efficiency": res.packing_efficiency,
            "packing_efficiency_std": res.packing_efficiency_std,
            "space_utilization": res.space_utilization,
            "overlap_gap_max": res.overlap_gap_max,
            "validity_rate": res.validity_rate,
            "compaction_ratio": res.compaction_ratio,
            "train_s": round(time.time() - t0, 1),
        }
        curve.append(row)
        print(f"  ts={ts:>7}: eff={row['packing_efficiency']:.2f}±{row['packing_efficiency_std']:.2f} "
              f"util={row['space_utilization']:.2f} gap={row['overlap_gap_max']:.2f} "
              f"valid={row['validity_rate']:.2f} ({row['train_s']}s)", flush=True)

    with open(args.out, "w") as f:
        json.dump({"device": device, "seed": args.seed, "curve": curve}, f, indent=2)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
