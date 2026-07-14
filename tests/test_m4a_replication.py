"""Milestone 4a tests: training-seed replication aggregation + loop wiring."""

from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rltetris.evaluate import EvalResult, aggregate_replicates, compare
from rltetris.loop import ExperimentLoop
from rltetris.budget import Budget
from rltetris.registry import RunRegistry
from rltetris.reward import RewardConfig, CUBED_BASELINE
from rltetris.train import TrainOutcome


def _res(eff, cfg=None):
    cfg = cfg or CUBED_BASELINE
    return EvalResult(
        reward_config=cfg.to_dict(), n_seeds=8,
        packing_efficiency=eff, space_utilization=eff, bbox_area=1.0,
        validity_rate=1.0, placement_time=0.1,
        packing_efficiency_std=0.5, space_utilization_std=0.5,
        overlap_gap_max=0.0, per_seed_efficiency=[eff] * 8,
        initial_bbox_area=1000.0, compaction_ratio=0.2,
    )


def test_aggregate_uses_training_seed_means_as_samples():
    # Three training seeds with different mean efficiencies.
    reps = [_res(20.0), _res(22.0), _res(24.0)]
    agg = aggregate_replicates(reps)
    assert agg.n_seeds == 3
    assert abs(agg.packing_efficiency - 22.0) < 1e-9
    # per_seed_efficiency is now the per-training-seed means (the replication
    # unit), not the eval-seed vector.
    assert agg.per_seed_efficiency == [20.0, 22.0, 24.0]
    assert agg.packing_efficiency_std > 0  # captures training-seed spread


def test_aggregate_single_passthrough():
    r = _res(23.0)
    assert aggregate_replicates([r]) is r


def test_replication_separates_reward_effect_from_seed_noise():
    # An incumbent that varies a lot across training seeds vs a candidate whose
    # mean is only slightly higher -> should NOT be a significant win.
    inc = aggregate_replicates([_res(20.0), _res(26.0), _res(23.0)])   # mean 23, high spread
    cand = aggregate_replicates([_res(23.5), _res(24.5), _res(24.0)])  # mean ~24, low spread
    c = compare(inc, cand, alpha=0.05, min_effect=0.5)
    # ~+1 point but swamped by the incumbent's training-seed variance.
    assert c.wins is False


def _stub_train(config, timesteps, run_dir, seed=0, timeout_s=None, variant_id=None, **kw):
    os.makedirs(run_dir, exist_ok=True)
    return None, TrainOutcome(
        run_dir=run_dir, model_path=os.path.join(run_dir, "model.zip"),
        timesteps_requested=timesteps, timesteps_completed=timesteps,
        timed_out=False, wall_clock_s=0.01, wandb_run_id=None,
    )


class _StubProposer:
    def __init__(self):
        self._e = 3.0

    def propose(self, parent, banned_axes=frozenset()):
        self._e += 0.25

        class P:
            config = parent.mutate(util_exponent=self._e)
            hypothesis = "bump util_exponent"
            axis = "util_exponent"
            parent_summary = parent.to_dict()
        return P()


def test_loop_replicates_across_seeds_and_charges_budget():
    with tempfile.TemporaryDirectory() as tmp:
        bp = os.path.join(tmp, "baselines.json")
        with open(bp, "w") as f:
            json.dump({"meta": {}, "baselines": {"cubed": _res(23.36).to_dict()}}, f)

        train_calls = {"seeds": []}

        def counting_train(config, timesteps, run_dir, seed=0, **kw):
            train_calls["seeds"].append(seed)
            return _stub_train(config, timesteps, run_dir, seed=seed, **kw)

        # Candidate always evaluates at the incumbent level -> reject -> patience.
        def eval_fn(model, cfg, protocol):
            return _res(23.36, cfg)

        budget = Budget(max_wallclock_s=9999, max_variants=1, max_total_timesteps=10**9,
                        kill_switch_path=os.path.join(tmp, "STOP"))
        loop = ExperimentLoop(
            budget=budget, registry=RunRegistry(os.path.join(tmp, "r.jsonl")),
            proposer=_StubProposer(), timesteps_per_variant=1000,
            train_seeds=[0, 1, 2], runs_root=os.path.join(tmp, "runs"),
            patience=5, baselines_path=bp, train_fn=counting_train, eval_fn=eval_fn,
        )
        summary = loop.run()

        # One variant, trained on all three seeds.
        assert train_calls["seeds"] == [0, 1, 2]
        # Budget charged 3 x 1000 timesteps for the single variant.
        assert budget.timesteps_used == 3000
        assert summary["n_variants"] == 1


if __name__ == "__main__":
    import traceback

    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
