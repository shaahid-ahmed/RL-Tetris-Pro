"""Milestone 4 tests: the bounded-mutation reward-variant proposer.

Pure proposer logic -- no training, no wandb, no env construction.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rltetris.propose import BOUNDS, MUTABLE_AXES, Proposer
from rltetris.reward import CUBED_BASELINE


def _diff_fields(parent, child):
    pd, cd = parent.to_dict(), child.to_dict()
    return [k for k in pd if pd[k] != cd[k]]


def test_determinism_same_seed_same_sequence():
    a, b = Proposer(rng_seed=42), Proposer(rng_seed=42)
    for _ in range(50):
        pa = a.propose(CUBED_BASELINE)
        pb = b.propose(CUBED_BASELINE)
        assert pa.config == pb.config
        assert pa.axis == pb.axis
        assert pa.hypothesis == pb.hypothesis
        assert pa.parent_summary == pb.parent_summary


def test_exactly_one_field_differs():
    prop = Proposer(rng_seed=1)
    for _ in range(100):
        p = prop.propose(CUBED_BASELINE)
        changed = _diff_fields(CUBED_BASELINE, p.config)
        assert len(changed) == 1, f"expected 1 changed field, got {changed}"
        assert changed[0] == p.axis


def test_bounds_respected_over_many_proposals():
    prop = Proposer(rng_seed=7)
    for _ in range(300):
        p = prop.propose(CUBED_BASELINE)
        value = getattr(p.config, p.axis)
        lo, hi = BOUNDS[p.axis]
        assert lo <= value <= hi, f"{p.axis}={value} outside [{lo}, {hi}]"
        assert p.config.util_exponent >= 0.5 and p.config.util_exponent <= 6.0
        assert p.config.dist_weight <= 0.0, "dist_weight must never be positive"
        # Overlap axes are inert (env reverts collisions) and have zero
        # priority, so they are never drawn while effective axes remain.
        assert p.axis not in ("overlap_penalty_weight", "invalid_penalty")


def test_banned_axes_never_mutated():
    prop = Proposer(rng_seed=3)
    banned = {"util_exponent", "util_weight"}
    for _ in range(150):
        p = prop.propose(CUBED_BASELINE, banned_axes=banned)
        assert p.axis not in banned
        assert p.config.util_exponent == CUBED_BASELINE.util_exponent
        assert p.config.util_weight == CUBED_BASELINE.util_weight


def test_all_axes_banned_raises():
    prop = Proposer(rng_seed=0)
    try:
        prop.propose(CUBED_BASELINE, banned_axes=set(MUTABLE_AXES))
    except ValueError as e:
        assert "banned" in str(e)
    else:
        raise AssertionError("expected ValueError when every axis is banned")


def test_only_inert_axes_left_still_proposes():
    # Ban every effective axis; the proposer should fall back to the inert
    # overlap axes (uniform draw) rather than refuse.
    prop = Proposer(rng_seed=5)
    banned = set(MUTABLE_AXES) - {"overlap_penalty_weight", "invalid_penalty"}
    p = prop.propose(CUBED_BASELINE, banned_axes=banned)
    assert p.axis in ("overlap_penalty_weight", "invalid_penalty")


def test_hypothesis_mentions_axis():
    prop = Proposer(rng_seed=9)
    for _ in range(50):
        p = prop.propose(CUBED_BASELINE)
        assert isinstance(p.hypothesis, str) and p.hypothesis.strip()
        assert p.axis in p.hypothesis, f"{p.axis!r} not in {p.hypothesis!r}"


def test_proposal_never_equals_parent():
    prop = Proposer(rng_seed=11)
    for _ in range(200):
        p = prop.propose(CUBED_BASELINE)
        assert p.config != CUBED_BASELINE


def test_no_repeated_axis_value_pairs_in_session():
    # The seen-set should keep early proposals novel (repeats only become
    # allowed after ~20 collisions on an axis, which a fixed-seed run of this
    # size does not reach).
    prop = Proposer(rng_seed=13)
    pairs = []
    for _ in range(200):
        p = prop.propose(CUBED_BASELINE)
        pairs.append((p.axis, getattr(p.config, p.axis)))
    assert len(set(pairs)) == len(pairs), "duplicate (axis, value) proposed"


def test_parent_summary_matches_parent():
    prop = Proposer(rng_seed=2)
    p = prop.propose(CUBED_BASELINE)
    assert p.parent_summary == CUBED_BASELINE.to_dict()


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
