"""Freeze the manually-tuned baselines under the frozen evaluation protocol
(Milestone 2 exit criterion).

SPEC section 3 confirms no baseline number was ever recorded, so the two legacy
rewards (linear ratio, cubed ratio) are trained here under identical conditions
and measured under the frozen protocol. Their metric vectors become the
"existing manually-tuned result" that later variants must honestly beat.

A random (untrained) policy is also evaluated as a floor reference.

Usage:
    python scripts/freeze_baselines.py --timesteps 50000 --seed 0
Writes results/baselines.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rltetris.reward import LINEAR_BASELINE, CUBED_BASELINE
from rltetris.evaluate import evaluate, EvalProtocol
from rltetris.train import train_ppo, resolve_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=50000, help="training timesteps per baseline")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default=None, help="cpu/cuda; default auto-detect")
    ap.add_argument("--out", type=str, default="results/baselines.json")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    protocol = EvalProtocol()
    device = resolve_device(args.device)
    print(f"device={device} timesteps={args.timesteps} seed={args.seed} "
          f"eval_seeds={list(protocol.seeds)} max_steps={protocol.max_steps}")

    results = {
        "meta": {
            "timesteps": args.timesteps,
            "seed": args.seed,
            "device": device,
            "eval_protocol": {"seeds": list(protocol.seeds), "max_steps": protocol.max_steps},
            "objective": "bounding-box minimization (NOT the albano strip-packing benchmark; "
                         "utilization here is not comparable to published albano results)",
        },
        "baselines": {},
    }

    # Random-policy floor (no training).
    print("\n[random] evaluating untrained random policy ...")
    t0 = time.time()
    rnd = evaluate(None, LINEAR_BASELINE, protocol)
    print(f"  eff={rnd.packing_efficiency:.3f}+/-{rnd.packing_efficiency_std:.3f} "
          f"util={rnd.space_utilization:.3f} validity={rnd.validity_rate:.2f} "
          f"gap_max={rnd.overlap_gap_max:.4f} ({time.time()-t0:.0f}s)")
    results["baselines"]["random"] = rnd.to_dict()

    for name, cfg in (("linear", LINEAR_BASELINE), ("cubed", CUBED_BASELINE)):
        print(f"\n[{name}] training PPO for {args.timesteps} timesteps ...")
        t0 = time.time()
        model = train_ppo(cfg, timesteps=args.timesteps, seed=args.seed, device=device)
        print(f"  trained in {time.time()-t0:.0f}s; evaluating ...")
        res = evaluate(model, cfg, protocol)
        print(f"  eff={res.packing_efficiency:.3f}+/-{res.packing_efficiency_std:.3f} "
              f"util={res.space_utilization:.3f} validity={res.validity_rate:.2f} "
              f"gap_max={res.overlap_gap_max:.4f}")
        results["baselines"][name] = res.to_dict()

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
