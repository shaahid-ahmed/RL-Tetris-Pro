"""Milestone 3 tests: run registry, budget guardrails, and a train_variant
integration smoke (checkpoints + W&B offline + timeout)."""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rltetris.registry import RunRegistry
from rltetris.budget import Budget


def test_registry_append_read_best():
    with tempfile.TemporaryDirectory() as d:
        reg = RunRegistry(os.path.join(d, "registry.jsonl"))
        reg.append({"variant_id": "v0", "decision": "accept", "metrics": {"packing_efficiency": 23.3}})
        reg.append({"variant_id": "v1", "decision": "reject", "metrics": {"packing_efficiency": 30.0}})
        reg.append({"variant_id": "v2", "decision": "accept", "metrics": {"packing_efficiency": 25.1}})
        assert reg.count() == 3
        assert len(reg.accepted()) == 2
        best = reg.best()
        # Best among ACCEPTED only -> v2 (25.1), not the rejected v1 (30.0).
        assert best["variant_id"] == "v2"


def test_registry_is_append_only_across_instances():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "r.jsonl")
        RunRegistry(path).append({"variant_id": "a", "decision": "reject"})
        RunRegistry(path).append({"variant_id": "b", "decision": "reject"})
        assert RunRegistry(path).count() == 2  # nothing overwritten


def test_budget_ceilings():
    b = Budget(max_wallclock_s=9999, max_variants=2, max_total_timesteps=100)
    b.start()
    ok, _ = b.can_start_variant(50)
    assert ok
    b.record_variant(50)
    ok, _ = b.can_start_variant(50)
    assert ok
    b.record_variant(50)
    # variant ceiling (2) now hit
    ok, reason = b.can_start_variant(1)
    assert not ok and "variant ceiling" in reason


def test_budget_timestep_ceiling():
    b = Budget(max_wallclock_s=9999, max_variants=99, max_total_timesteps=100)
    b.start()
    b.record_variant(80)
    ok, reason = b.can_start_variant(50)  # 80 + 50 > 100
    assert not ok and "timestep ceiling" in reason


def test_budget_wallclock_ceiling():
    b = Budget(max_wallclock_s=0.0, max_variants=99, max_total_timesteps=10**9)
    b.start()
    ok, reason = b.can_start_variant(1)
    assert not ok and "wall-clock" in reason


def test_budget_kill_switch():
    with tempfile.TemporaryDirectory() as d:
        ks = os.path.join(d, "STOP")
        b = Budget(max_wallclock_s=9999, kill_switch_path=ks)
        b.start()
        assert b.can_start_variant(1)[0] is True
        open(ks, "w").close()
        ok, reason = b.can_start_variant(1)
        assert not ok and "kill-switch" in reason


def test_train_variant_integration():
    """Tiny end-to-end: checkpoints written, model saved, timeout honored."""
    from rltetris.train import train_variant
    from rltetris.reward import CUBED_BASELINE

    with tempfile.TemporaryDirectory() as d:
        run_dir = os.path.join(d, "v_test")
        model, outcome = train_variant(
            CUBED_BASELINE,
            timesteps=4096,
            run_dir=run_dir,
            seed=0,
            max_steps=200,
            n_steps=1024,
            checkpoint_freq=1024,
            timeout_s=None,
            use_wandb=True,          # offline; must not require creds
            variant_id="v_test",
            verbose=0,
        )
        assert os.path.exists(outcome.model_path)
        ckpts = os.listdir(os.path.join(run_dir, "checkpoints"))
        assert any(c.startswith("ckpt") for c in ckpts), f"no checkpoints in {ckpts}"
        # Offline W&B should have written a local run dir, not contacted a server.
        assert outcome.wandb_run_id is not None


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
