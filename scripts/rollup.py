"""Generate the session rollup (summary.md + rollup.png) from a registry.

Usage:
    python scripts/rollup.py --registry results/registry.jsonl --out-dir results
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rltetris.rollup import generate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registry", type=str, default="results/registry.jsonl")
    ap.add_argument("--out-dir", type=str, default="results")
    ap.add_argument("--sigma", type=float, default=2.0)
    args = ap.parse_args()

    if not os.path.exists(args.registry):
        raise SystemExit(f"registry not found: {args.registry}")

    out = generate(args.registry, out_dir=args.out_dir, sigma=args.sigma)
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
