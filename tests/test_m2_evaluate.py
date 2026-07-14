"""Milestone 2 tests: frozen evaluation protocol + win-gate.

These use the random policy (no training) so they run fast and deterministically.
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rltetris.reward import LINEAR_BASELINE
from rltetris.evaluate import evaluate, compare, EvalProtocol, EvalResult


PROTO = EvalProtocol(seeds=(1000, 1001, 1002), max_steps=200)


def test_eval_is_deterministic():
    r1 = evaluate(None, LINEAR_BASELINE, PROTO)
    r2 = evaluate(None, LINEAR_BASELINE, PROTO)
    assert r1.per_seed_efficiency == r2.per_seed_efficiency
    assert r1.packing_efficiency == r2.packing_efficiency


def test_collision_free_invariant_holds():
    # In collision-free mode the env reverts colliding moves, so
    # packing_efficiency == space_utilization and validity == 1.
    r = evaluate(None, LINEAR_BASELINE, PROTO, allow_overlap=False)
    assert r.validity_rate == 1.0
    assert r.overlap_gap_max < 1e-6
    assert abs(r.packing_efficiency - r.space_utilization) < 1e-6


def test_overlap_mode_produces_overlaps():
    # The enriched env (allow_overlap=True) lets a random policy create
    # overlaps, so the honest metric diverges from utilization for at least
    # some seeds (overlap_gap > 0). This is what makes the overlap reward axes
    # live and the M5 gaming detector meaningful.
    r = evaluate(None, LINEAR_BASELINE, PROTO, allow_overlap=True)
    assert r.overlap_gap_max > 1e-6


def test_result_serializable():
    r = evaluate(None, LINEAR_BASELINE, PROTO)
    d = r.to_dict()
    assert "packing_efficiency" in d and "reward_config" in d
    assert d["n_seeds"] == PROTO.n


# Fixed zero-mean shape so per-seed samples have a controllable spread and a
# mean exactly equal to `eff` (mean of _BASE8 is 0).
_BASE8 = [-1.4, -1.0, -0.6, -0.2, 0.2, 0.6, 1.0, 1.4]


def _fake(eff, std, validity=1.0):
    samples = [eff + std * b for b in _BASE8]
    return EvalResult(
        reward_config={}, n_seeds=len(samples),
        packing_efficiency=eff, space_utilization=eff, bbox_area=1.0,
        validity_rate=validity, placement_time=0.0,
        packing_efficiency_std=std, space_utilization_std=std,
        overlap_gap_max=0.0, per_seed_efficiency=samples,
    )


def test_wingate_accepts_significant_and_meaningful():
    # +2 points with tight spread -> significant AND clears effect size.
    inc = _fake(20.0, 0.5)
    cand = _fake(22.0, 0.5)
    c = compare(inc, cand, alpha=0.05, min_effect=0.5)
    assert c.wins is True
    assert c.p_value < 0.05 and c.effect >= 0.5


def test_wingate_effect_size_blocks_trivial_but_significant():
    # Tiny spread makes a +0.3 gap statistically significant, but it is below
    # the practical effect size -> must NOT win. (This is the guard against
    # chasing noise-free-but-meaningless gains.)
    inc = _fake(20.0, 0.02)
    cand = _fake(20.3, 0.02)
    c = compare(inc, cand, alpha=0.05, min_effect=0.5)
    assert c.p_value < 0.05          # it IS significant
    assert c.wins is False           # ...but effect size blocks it


def test_wingate_significance_blocks_noisy_gain():
    # +0.6 clears the effect size, but with large spread it is not significant.
    inc = _fake(20.0, 5.0)
    cand = _fake(20.6, 5.0)
    c = compare(inc, cand, alpha=0.05, min_effect=0.5)
    assert c.effect >= 0.5           # clears practical bar
    assert c.wins is False           # ...but not statistically significant


def test_wingate_is_not_oversrict_like_old_std_band():
    # The old std-band gate demanded ~+2sigma of the population std (~+2.8 here);
    # a genuine +1.5-point gain over 8 seeds with std 1.0 SHOULD now be accepted.
    inc = _fake(20.0, 1.0)
    cand = _fake(21.5, 1.0)
    assert compare(inc, cand, alpha=0.05, min_effect=0.5).wins is True


def test_wingate_blocks_validity_regression():
    inc = _fake(20.0, 0.5, validity=1.0)
    cand = _fake(40.0, 0.5, validity=0.8)  # higher eff but worse validity
    c = compare(inc, cand)
    assert c.wins is False
    assert "validity" in c.rationale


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
