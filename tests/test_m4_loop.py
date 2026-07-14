"""Milestone 4 tests: the autonomous experiment loop, run entirely against
stub train/eval/proposer functions (no SB3, no wandb, no real training)."""

from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rltetris.budget import Budget
from rltetris.evaluate import EvalResult
from rltetris.loop import ExperimentLoop
from rltetris.registry import RunRegistry
from rltetris.reward import RewardConfig, CUBED_BASELINE
from rltetris.train import TrainOutcome


# --- stubs ----------------------------------------------------------------

def _result(cfg: RewardConfig, eff: float, std: float = 0.5, validity: float = 1.0) -> EvalResult:
    return EvalResult(
        reward_config=cfg.to_dict(), n_seeds=8,
        packing_efficiency=eff, space_utilization=eff, bbox_area=1.0,
        validity_rate=validity, placement_time=0.1,
        packing_efficiency_std=std, space_utilization_std=std,
        overlap_gap_max=0.0, per_seed_efficiency=[eff] * 8,
    )


def _stub_train_ok(config, timesteps, run_dir, seed=0, timeout_s=None, variant_id=None, **kw):
    return None, TrainOutcome(
        run_dir=run_dir, model_path=os.path.join(run_dir, "model.zip"),
        timesteps_requested=timesteps, timesteps_completed=timesteps,
        timed_out=False, wall_clock_s=0.01, wandb_run_id=None,
    )


class StubProposer:
    """Deterministic single-axis proposer that records the parents it saw."""

    def __init__(self):
        self.parents = []
        self._exp = 3.0

    def propose(self, parent: RewardConfig, banned_axes=frozenset()):
        self.parents.append(parent)
        self._exp += 0.25  # always a fresh, in-bounds value

        class P:
            config = parent.mutate(util_exponent=self._exp)
            hypothesis = f"raise util_exponent to {self._exp} to sharpen the gradient"
            axis = "util_exponent"
            parent_summary = parent.to_dict()

        return P()


def _make_session(tmp, incumbent_eff=23.36):
    """Write a baselines.json + return (registry, baselines_path)."""
    baselines_path = os.path.join(tmp, "baselines.json")
    with open(baselines_path, "w") as f:
        json.dump({
            "meta": {},
            "baselines": {"cubed": _result(CUBED_BASELINE, incumbent_eff, std=0.5).to_dict()},
        }, f)
    registry = RunRegistry(os.path.join(tmp, "registry.jsonl"))
    return registry, baselines_path


def _loop(tmp, registry, baselines_path, eval_fn, train_fn=_stub_train_ok, **kw):
    defaults = dict(
        budget=Budget(max_wallclock_s=9999, max_variants=50,
                      max_total_timesteps=10**9,
                      kill_switch_path=os.path.join(tmp, "STOP")),
        registry=registry,
        proposer=StubProposer(),
        timesteps_per_variant=1000,
        runs_root=os.path.join(tmp, "runs"),
        patience=3,
        sigma=2.0,
        baselines_path=baselines_path,
        incumbent_name="cubed",
        train_fn=train_fn,
        eval_fn=eval_fn,
    )
    defaults.update(kw)
    return ExperimentLoop(**defaults)


# --- tests ------------------------------------------------------------------

def test_accept_path_updates_incumbent():
    with tempfile.TemporaryDirectory() as tmp:
        registry, bp = _make_session(tmp)
        effs = iter([40.0, 60.0, 60.5, 60.6])  # first two clear +2sigma, then stall

        def eval_fn(model, cfg, protocol):
            return _result(cfg, next(effs, 60.6), std=0.1)

        proposer = StubProposer()
        loop = _loop(tmp, registry, bp, eval_fn, proposer=proposer, patience=2)
        summary = loop.run()

        assert summary["n_accepted"] >= 2
        # After the first accept, the next proposal's parent must be the
        # accepted config, not the original incumbent.
        assert proposer.parents[0] == CUBED_BASELINE
        assert proposer.parents[1] != CUBED_BASELINE
        assert proposer.parents[1].util_exponent == 3.25
        assert summary["final_incumbent_efficiency"] > 23.36


def test_reject_and_patience_convergence():
    with tempfile.TemporaryDirectory() as tmp:
        registry, bp = _make_session(tmp)

        def eval_fn(model, cfg, protocol):
            return _result(cfg, 23.36, std=0.5)  # never beats incumbent

        loop = _loop(tmp, registry, bp, eval_fn, patience=3)
        summary = loop.run()
        assert summary["n_variants"] == 3
        assert summary["n_accepted"] == 0
        assert "patience" in summary["stop_reason"]


def test_budget_variant_ceiling_stops():
    with tempfile.TemporaryDirectory() as tmp:
        registry, bp = _make_session(tmp)

        def eval_fn(model, cfg, protocol):
            return _result(cfg, 23.36)

        loop = _loop(tmp, registry, bp, eval_fn,
                     budget=Budget(max_wallclock_s=9999, max_variants=1,
                                   max_total_timesteps=10**9,
                                   kill_switch_path=os.path.join(tmp, "STOP")),
                     patience=99)
        summary = loop.run()
        assert summary["n_variants"] == 1
        assert "variant ceiling" in summary["stop_reason"]


def test_registry_audit_trail_complete():
    with tempfile.TemporaryDirectory() as tmp:
        registry, bp = _make_session(tmp)

        def eval_fn(model, cfg, protocol):
            return _result(cfg, 23.36)

        loop = _loop(tmp, registry, bp, eval_fn, patience=2)
        loop.run()

        records = registry.read_all()
        kinds = [r.get("record") for r in records]
        assert kinds[0] == "session_start"
        assert kinds[-1] == "session_end"
        variants = [r for r in records if r.get("record") == "variant"]
        assert len(variants) == 2
        for v in variants:
            assert v["hypothesis"]
            assert v["rationale"]
            assert v["reward_config"]["util_exponent"] != 3.0
            assert "budget" in v


def test_error_resilience():
    with tempfile.TemporaryDirectory() as tmp:
        registry, bp = _make_session(tmp)
        calls = {"n": 0}

        def flaky_train(config, timesteps, run_dir, **kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("simulated trainer crash")
            return _stub_train_ok(config, timesteps, run_dir, **kw)

        def eval_fn(model, cfg, protocol):
            return _result(cfg, 23.36)

        loop = _loop(tmp, registry, bp, eval_fn, train_fn=flaky_train, patience=3)
        summary = loop.run()

        assert summary["n_variants"] == 3  # crash + 2 rejects = patience(3)
        errors = [r for r in registry.read_all() if r.get("decision") == "error"]
        assert len(errors) == 1
        assert "simulated trainer crash" in errors[0]["rationale"]


def test_kill_switch_stops_before_first_variant():
    with tempfile.TemporaryDirectory() as tmp:
        registry, bp = _make_session(tmp)
        ks = os.path.join(tmp, "STOP")
        open(ks, "w").close()

        def eval_fn(model, cfg, protocol):
            raise AssertionError("must never be called")

        loop = _loop(tmp, registry, bp, eval_fn)
        summary = loop.run()
        assert summary["n_variants"] == 0
        assert "kill-switch" in summary["stop_reason"]


def test_degenerate_hook_bans_axis():
    with tempfile.TemporaryDirectory() as tmp:
        registry, bp = _make_session(tmp)

        def eval_fn(model, cfg, protocol):
            return _result(cfg, 50.0, std=0.1)  # would otherwise win

        loop = _loop(tmp, registry, bp, eval_fn, patience=2)
        loop.check_degenerate = lambda res, out: ["synthetic failure signature"]
        summary = loop.run()

        assert summary["n_accepted"] == 0
        assert "util_exponent" in loop.banned_axes
        degen = [r for r in registry.read_all() if r.get("decision") == "degenerate"]
        assert degen and "synthetic failure signature" in degen[0]["rationale"]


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
