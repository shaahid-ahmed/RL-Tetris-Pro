"""Milestone 1 smoke tests: parameterized reward + reproducible headless env.

Run with:  python -m pytest tests/test_m1_env.py -q
(or directly:  python tests/test_m1_env.py)
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rltetris.reward import (
    RewardConfig,
    RewardContext,
    compute_reward,
    LINEAR_BASELINE,
    CUBED_BASELINE,
)


def _ctx(util, **kw):
    base = dict(
        space_utilization=util,
        overlap_pairs=0,
        overlap_area=0.0,
        total_pairwise_distance=0.0,
        bbox_area=100.0,
        prev_bbox_area=100.0,
        is_invalid=False,
        done=False,
    )
    base.update(kw)
    return RewardContext(**base)


def test_linear_baseline_reproduces_ratio():
    # gym_env.py: reward == ratio
    for util in (0.0, 12.5, 73.0, 100.0):
        assert compute_reward(LINEAR_BASELINE, _ctx(util)) == util


def test_cubed_baseline_reproduces_ratio_cubed():
    # model_ppo.py: reward == ratio ** 3
    for util in (0.0, 2.0, 73.0, 100.0):
        assert compute_reward(CUBED_BASELINE, _ctx(util)) == util ** 3


def test_overlap_penalty_and_invalid_subtract():
    cfg = RewardConfig(overlap_penalty_weight=5.0, overlap_mode="pairs", invalid_penalty=10.0)
    r = compute_reward(cfg, _ctx(50.0, overlap_pairs=3, is_invalid=True))
    # 50 (util) - 5*3 (overlap) - 10 (invalid) = 25
    assert r == 25.0


def test_terminal_bonus_only_when_done():
    cfg = RewardConfig(terminal_bonus=1000.0)
    assert compute_reward(cfg, _ctx(100.0, done=False)) == 100.0
    assert compute_reward(cfg, _ctx(100.0, done=True)) == 1100.0


def test_mutate_validates():
    cfg = LINEAR_BASELINE.mutate(util_exponent=2.0)
    assert cfg.util_exponent == 2.0
    try:
        LINEAR_BASELINE.mutate(overlap_mode="bogus")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_env_deterministic_and_headless():
    from rltetris.env import MovingPolygonsEnv, PER_PIECE_FEATURES, GLOBAL_FEATURES

    def rollout(seed):
        env = MovingPolygonsEnv(reward_config=LINEAR_BASELINE, max_steps=25)
        obs, _ = env.reset(seed=seed)
        # Observation is the geometric vector: n_pieces*7 + 3.
        assert obs.shape == (env.n_pieces * PER_PIECE_FEATURES + GLOBAL_FEATURES,)
        rewards, obss = [], [obs.copy()]
        # Fixed deterministic (piece, primitive) action sequence.
        seq = [(i % env.n_pieces, m) for i, m in enumerate([1, 2, 3, 4, 5, 6, 9, 10, 0] * 3)]
        for a in seq:
            obs, r, done, trunc, info = env.step(a)
            rewards.append(r)
            obss.append(obs.copy())
            if done or trunc:
                break
        env.close()
        return rewards, obss

    r1, o1 = rollout(123)
    r2, o2 = rollout(123)
    assert r1 == r2, "same seed must give identical rewards"
    assert all((a == b).all() for a, b in zip(o1, o2)), "same seed must give identical observations"

    r3, _ = rollout(999)
    assert r1 != r3, "different seeds should differ (initial layout is random)"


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
