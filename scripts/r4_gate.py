"""R4 learnability gate -- CORRECTED (post validity-discrepancy investigation).

The first R4 gate concluded "training is completely inert." The discrepancy
investigation (R4_DISCREPANCY_INVESTIGATION.md) showed that verdict was wrong:
the trained policy learned overlap avoidance (validity 0/8 -> 5/8, Fisher
p=0.013) that the efficiency-only success metric could not see, and the C2
collapse test conflated "few move primitives" with "no learning." This gate
fixes both, per the approved plan:

  Success metric -> LEGALITY-AWARE. C1/C3 now decide on ``legal_efficiency``
     (union/bbox counted only for VALID layouts; invalid episodes contribute a
     fixed penalty, default 0.0). Choice (a) of the plan; see the report for the
     justification and tradeoff. Raw efficiency + validity are still reported.

  C1 positive learning curve: higher budget significantly beats lower on
     legal_efficiency (Welch + effect size).
  C2 no constant-action collapse -> STATE-DEPENDENCE, not primitive entropy.
     The deterministic policy must (i) emit more than one distinct action across
     diverse probe states, and (ii) differ from the untrained (random-init)
     policy -- i.e. behave as a state-dependent function shaped by training, not
     a fixed constant. Primitive/piece diversity is reported as a diagnostic.
  C3 beats the random/untrained floor on legal_efficiency.

Also: models are SAVED (checkpoints + model.zip) this run; union vs bbox area is
decomposed across random/low/high; validity significance is tested with Fisher
exact; and the verdict is re-checked at a smaller sample (n=8) to flag fragility.

Usage: python scripts/r4_gate.py --low 25000 --high 100000 --n-seeds 24
Writes results/r4_gate_corrected.json.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("WANDB_MODE", "disabled")

import numpy as np

from rltetris.reward import CUBED_BASELINE
from rltetris.evaluate import evaluate, compare, EvalProtocol
from rltetris.train import train_variant, resolve_device
from rltetris.env import MovingPolygonsEnv, N_MOVE_PRIMITIVES

# C2 (state-dependence) thresholds, pre-registered.
MIN_DISTINCT_ACTIONS = 2        # not a single constant action across probe states
MIN_DIVERGENCE_FROM_UNTRAINED = 0.10   # fraction of probe states where trained != untrained

INVALID_PENALTY_VALUE = 0.0     # score an invalid episode contributes to legal_efficiency


def _fisher_one_sided(a_valid, a_total, b_valid, b_total):
    """One-sided Fisher exact p-value for H1: group B has a higher valid rate
    than group A. Uses scipy if available, else an exact hypergeometric sum."""
    b_invalid = b_total - b_valid
    a_invalid = a_total - a_valid
    try:
        from scipy import stats
        # table [[b_valid, b_invalid],[a_valid, a_invalid]], alternative='greater'
        _, p = stats.fisher_exact([[b_valid, b_invalid], [a_valid, a_invalid]],
                                  alternative="greater")
        return float(p)
    except Exception:
        from math import comb
        n = a_total + b_total
        k = a_valid + b_valid          # total valids
        # P(B_valid >= observed) under hypergeometric (draw b_total from n, k valids)
        obs = b_valid
        p = 0.0
        for x in range(obs, min(k, b_total) + 1):
            p += comb(k, x) * comb(n - k, b_total - x)
        p /= comb(n, b_total)
        return float(p)


def build_untrained(seed, max_steps):
    """A freshly-initialized (untrained) PPO policy -- the random-init baseline
    the trained policy's behavior is compared against for the C2 test."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    def _factory():
        return MovingPolygonsEnv(reward_config=CUBED_BASELINE, max_steps=max_steps)

    env = DummyVecEnv([_factory])
    env.seed(seed)
    return PPO("MlpPolicy", env, seed=seed, device=resolve_device())


def state_dependence_stats(model, untrained, probe_seeds=(3000, 3001, 3002, 3003),
                           max_steps=880):
    """C2 (corrected): probe the deterministic policy on diverse on-policy states
    and measure whether its action is STATE-DEPENDENT (learning via any behavior,
    even a narrow one) versus a fixed constant action (true collapse).

    Returns diagnostics + the two pass signals:
      * distinct_actions: distinct (piece, primitive) tuples over all probe states
      * divergence_from_untrained: fraction of probe states where the trained
        deterministic action differs from the untrained (random-init) policy's
    """
    all_actions, all_pieces, all_prims = [], [], []
    per_seed_piece_sets = []
    differ = 0
    total = 0
    for s in probe_seeds:
        env = MovingPolygonsEnv(reward_config=CUBED_BASELINE, max_steps=max_steps)
        obs, _ = env.reset(seed=s)
        seed_pieces = set()
        while True:
            a_tr, _ = model.predict(obs, deterministic=True)
            a_un, _ = untrained.predict(obs, deterministic=True)
            piece, prim = int(a_tr[0]), int(a_tr[1])
            all_actions.append((piece, prim))
            all_pieces.append(piece)
            all_prims.append(prim)
            seed_pieces.add(piece)
            if (piece, prim) != (int(a_un[0]), int(a_un[1])):
                differ += 1
            total += 1
            obs, r, done, trunc, info = env.step(a_tr)
            if done or trunc:
                break
        env.close()
        per_seed_piece_sets.append(sorted(seed_pieces))

    counts = collections.Counter(all_prims)
    freqs = {k: v / len(all_prims) for k, v in counts.items()}
    ent = -sum(f * math.log(f) for f in freqs.values() if f > 0)
    norm_ent = ent / math.log(N_MOVE_PRIMITIVES)
    divergence = differ / max(total, 1)

    # Generalization probe: are the pieces the policy acts on the SAME set every
    # seed (a fixed, instance-specific habit) or do they vary with the initial
    # layout (state-adaptive)? "identical every seed" => narrow/fixed.
    piece_sets_identical = all(ps == per_seed_piece_sets[0] for ps in per_seed_piece_sets)

    return {
        "distinct_actions": len({a for a in all_actions}),
        "distinct_pieces": len(set(all_pieces)),
        "distinct_primitives": len(set(all_prims)),
        "primitive_counts": dict(counts),
        "normalized_entropy": norm_ent,
        "divergence_from_untrained": divergence,
        "per_seed_piece_sets": per_seed_piece_sets,
        "piece_sets_identical_across_seeds": bool(piece_sets_identical),
        "n_probe_states": total,
    }


def _budget_report(tag, res):
    return {
        "packing_efficiency": [res.packing_efficiency, res.packing_efficiency_std],
        "legal_efficiency": [res.legal_efficiency, res.legal_efficiency_std],
        "validity_rate": res.validity_rate,
        "n_valid": int(round(res.validity_rate * res.n_seeds)),
        "n_seeds": res.n_seeds,
        "union_area": res.union_area,
        "bbox_area": res.bbox_area,
        "initial_bbox_area": res.initial_bbox_area,
        "compaction_ratio": res.compaction_ratio,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--low", type=int, default=25000)
    ap.add_argument("--high", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-seeds", type=int, default=24)
    ap.add_argument("--out", type=str, default="results/r4_gate_corrected.json")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    seeds = tuple(1000 + i for i in range(args.n_seeds))
    protocol = EvalProtocol(seeds=seeds)
    proto8 = EvalProtocol(seeds=seeds[:8])   # fragility check at the old n=8
    device = resolve_device()
    print(f"device={device} low={args.low} high={args.high} n_seeds={args.n_seeds} "
          f"(enriched overlap env, legality-aware metric)", flush=True)

    def ev(model, proto):
        return evaluate(model, CUBED_BASELINE, proto, allow_overlap=True,
                        invalid_penalty_value=INVALID_PENALTY_VALUE)

    # Random floor.
    print("[eval] random policy ...", flush=True)
    r_random = ev(None, protocol)
    print(f"  random legal_eff={r_random.legal_efficiency:.2f} "
          f"(raw {r_random.packing_efficiency:.2f}, valid {r_random.validity_rate:.2f})", flush=True)

    # Low + high training budgets -- SAVED to results/r4_models/{low,high}.
    print(f"[train] low={args.low} (saving checkpoints) ...", flush=True)
    t0 = time.time()
    m_low, out_low = train_variant(CUBED_BASELINE, timesteps=args.low,
                                   run_dir="results/r4_models/low", seed=args.seed,
                                   use_wandb=False, variant_id="r4_low")
    r_low = ev(m_low, protocol)
    print(f"  low legal_eff={r_low.legal_efficiency:.2f} "
          f"(raw {r_low.packing_efficiency:.2f}, valid {r_low.validity_rate:.2f}) "
          f"({time.time()-t0:.0f}s, saved {out_low.model_path})", flush=True)

    print(f"[train] high={args.high} (saving checkpoints) ...", flush=True)
    t0 = time.time()
    m_high, out_high = train_variant(CUBED_BASELINE, timesteps=args.high,
                                     run_dir="results/r4_models/high", seed=args.seed,
                                     use_wandb=False, variant_id="r4_high")
    r_high = ev(m_high, protocol)
    print(f"  high legal_eff={r_high.legal_efficiency:.2f} "
          f"(raw {r_high.packing_efficiency:.2f}, valid {r_high.validity_rate:.2f}) "
          f"({time.time()-t0:.0f}s, saved {out_high.model_path})", flush=True)

    # --- criteria (legality-aware) ---
    c1 = compare(r_low, r_high, metric="legal_efficiency")     # high beats low?
    c3 = compare(r_random, r_high, metric="legal_efficiency")  # high beats random?

    # C2: state-dependence vs constant-action collapse.
    untrained = build_untrained(seed=args.seed, max_steps=protocol.max_steps)
    c2 = state_dependence_stats(m_high, untrained, max_steps=protocol.max_steps)
    c2_pass = (c2["distinct_actions"] >= MIN_DISTINCT_ACTIONS
               and c2["divergence_from_untrained"] >= MIN_DIVERGENCE_FROM_UNTRAINED)

    # Validity significance (Fisher exact, one-sided).
    def nvalid(r):
        return int(round(r.validity_rate * r.n_seeds))
    fisher_rand_high = _fisher_one_sided(nvalid(r_random), r_random.n_seeds,
                                         nvalid(r_high), r_high.n_seeds)
    fisher_low_high = _fisher_one_sided(nvalid(r_low), r_low.n_seeds,
                                        nvalid(r_high), r_high.n_seeds)

    # Fragility: re-decide C1/C3 at n=8 on the same models.
    r_random8, r_low8, r_high8 = ev(None, proto8), ev(m_low, proto8), ev(m_high, proto8)
    c1_8 = compare(r_low8, r_high8, metric="legal_efficiency")
    c3_8 = compare(r_random8, r_high8, metric="legal_efficiency")

    report = {
        "device": device, "seed": args.seed, "n_seeds": args.n_seeds,
        "budgets": {"low": args.low, "high": args.high},
        "metric": "legal_efficiency (union/bbox on VALID layouts; invalid -> "
                  f"{INVALID_PENALTY_VALUE})",
        "by_budget": {
            "random": _budget_report("random", r_random),
            "low": _budget_report("low", r_low),
            "high": _budget_report("high", r_high),
        },
        "C1_learning_curve": {"pass": bool(c1.wins), "delta": c1.effect,
                              "p_value": c1.p_value, "rationale": c1.rationale},
        "C2_state_dependence": {"pass": bool(c2_pass), **c2,
                                "thresholds": {"min_distinct_actions": MIN_DISTINCT_ACTIONS,
                                               "min_divergence": MIN_DIVERGENCE_FROM_UNTRAINED}},
        "C3_beats_random": {"pass": bool(c3.wins), "delta": c3.effect,
                            "p_value": c3.p_value, "rationale": c3.rationale},
        "validity_significance": {
            "random_vs_high": {"n": [nvalid(r_random), r_random.n_seeds,
                                     nvalid(r_high), r_high.n_seeds],
                               "fisher_p_one_sided": fisher_rand_high},
            "low_vs_high": {"n": [nvalid(r_low), r_low.n_seeds,
                                  nvalid(r_high), r_high.n_seeds],
                            "fisher_p_one_sided": fisher_low_high},
        },
        "fragility_n8": {
            "C1_pass": bool(c1_8.wins), "C1_delta": c1_8.effect, "C1_p": c1_8.p_value,
            "C3_pass": bool(c3_8.wins), "C3_delta": c3_8.effect, "C3_p": c3_8.p_value,
            "note": "same trained models, first 8 eval seeds only",
        },
        "models": {"low": out_low.model_path, "high": out_high.model_path},
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2, default=str)

    def mark(b):
        return "PASS" if b else "FAIL"
    print("\n=========== R4 LEARNABILITY GATE (CORRECTED) ===========", flush=True)
    print(f"metric = legality-aware legal_efficiency (invalid episode -> {INVALID_PENALTY_VALUE})", flush=True)
    print(f"  random: legal_eff {r_random.legal_efficiency:5.2f}  "
          f"raw_eff {r_random.packing_efficiency:5.2f}  valid {nvalid(r_random)}/{r_random.n_seeds}", flush=True)
    print(f"  low   : legal_eff {r_low.legal_efficiency:5.2f}  "
          f"raw_eff {r_low.packing_efficiency:5.2f}  valid {nvalid(r_low)}/{r_low.n_seeds}", flush=True)
    print(f"  high  : legal_eff {r_high.legal_efficiency:5.2f}  "
          f"raw_eff {r_high.packing_efficiency:5.2f}  valid {nvalid(r_high)}/{r_high.n_seeds}", flush=True)
    print(f"C1 positive learning curve : {mark(c1.wins)}  "
          f"(legal_eff high {r_high.legal_efficiency:.2f} vs low {r_low.legal_efficiency:.2f}, "
          f"Δ={c1.effect:+.2f}, p={c1.p_value:.4f})", flush=True)
    print(f"C2 state-dependence (no collapse): {mark(c2_pass)}  "
          f"(distinct_actions={c2['distinct_actions']} (need ≥{MIN_DISTINCT_ACTIONS}), "
          f"divergence_from_untrained={c2['divergence_from_untrained']:.2f} "
          f"(need ≥{MIN_DIVERGENCE_FROM_UNTRAINED}); "
          f"distinct_pieces={c2['distinct_pieces']}, distinct_prims={c2['distinct_primitives']})", flush=True)
    print(f"C3 beats random floor      : {mark(c3.wins)}  "
          f"(legal_eff high {r_high.legal_efficiency:.2f} vs random {r_random.legal_efficiency:.2f}, "
          f"Δ={c3.effect:+.2f}, p={c3.p_value:.4f})", flush=True)
    print(f"validity Fisher: random→high p={fisher_rand_high:.4f}, low→high p={fisher_low_high:.4f}", flush=True)
    print(f"union/bbox: random U={r_random.union_area:.0f} B={r_random.bbox_area:.0f} | "
          f"low U={r_low.union_area:.0f} B={r_low.bbox_area:.0f} | "
          f"high U={r_high.union_area:.0f} B={r_high.bbox_area:.0f}", flush=True)
    print(f"fragility n=8: C1={mark(c1_8.wins)} (Δ={c1_8.effect:+.2f}) "
          f"C3={mark(c3_8.wins)} (Δ={c3_8.effect:+.2f})", flush=True)
    print("========================================================", flush=True)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
