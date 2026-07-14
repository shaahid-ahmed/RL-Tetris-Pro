"""Tests for the legality-aware success metric (corrected R4 gate).

Locks in two properties:
  * ``legal_efficiency`` equals raw efficiency when every layout is valid, and
    is pulled toward the penalty as invalid episodes appear;
  * ``compare(metric="legal_efficiency")`` DETECTS a purely validity-driven gain
    (same raw efficiency, more legal episodes) that ``compare()`` on the raw
    legality-blind metric MISSES -- the exact failure the discrepancy
    investigation surfaced.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rltetris.reward import LINEAR_BASELINE
from rltetris.evaluate import evaluate, compare, EvalProtocol, EvalResult


PROTO = EvalProtocol(seeds=(1000, 1001, 1002, 1003), max_steps=200)


def test_legal_equals_raw_when_all_valid():
    # Collision-free mode -> every layout valid -> legal_efficiency == raw.
    r = evaluate(None, LINEAR_BASELINE, PROTO, allow_overlap=False)
    assert r.validity_rate == 1.0
    assert abs(r.legal_efficiency - r.packing_efficiency) < 1e-9


def test_invalid_episodes_lower_legal_efficiency():
    # Enriched overlap mode -> a random policy produces some invalid layouts, so
    # legal_efficiency (invalid -> 0) is <= raw efficiency, with a gap iff any
    # episode was invalid.
    r = evaluate(None, LINEAR_BASELINE, PROTO, allow_overlap=True)
    assert r.legal_efficiency <= r.packing_efficiency + 1e-9
    if r.validity_rate < 1.0:
        assert r.legal_efficiency < r.packing_efficiency


def _res(raw_eff, valid_flags, penalty=0.0):
    """Synthetic EvalResult with per-seed raw efficiency ``raw_eff`` on every
    seed and validity given by ``valid_flags``; legal metric applies penalty to
    invalid seeds (mirrors evaluate())."""
    n = len(valid_flags)
    per_raw = [raw_eff] * n
    per_legal = [raw_eff if v else penalty for v in valid_flags]
    import numpy as np
    return EvalResult(
        reward_config={}, n_seeds=n,
        packing_efficiency=float(np.mean(per_raw)), space_utilization=raw_eff,
        bbox_area=1.0, validity_rate=float(np.mean([1.0 if v else 0.0 for v in valid_flags])),
        placement_time=0.0,
        packing_efficiency_std=float(np.std(per_raw)), space_utilization_std=0.0,
        overlap_gap_max=0.0, per_seed_efficiency=per_raw,
        legal_efficiency=float(np.mean(per_legal)),
        legal_efficiency_std=float(np.std(per_legal)),
        per_seed_legal_efficiency=per_legal,
    )


def test_legal_metric_detects_validity_gain_that_raw_metric_misses():
    # Two policies with IDENTICAL raw efficiency; the candidate is legal far more
    # often (2/8 -> 8/8). This is exactly the R4 situation.
    inc = _res(18.0, [1, 1, 0, 0, 0, 0, 0, 0])   # 2/8 valid
    cand = _res(18.0, [1, 1, 1, 1, 1, 1, 1, 1])  # 8/8 valid

    # Raw (legality-blind) metric: no difference -> cannot detect the gain.
    raw = compare(inc, cand, metric="packing_efficiency")
    assert abs(raw.effect) < 1e-9
    assert raw.wins is False

    # Legality-aware metric: large, significant gain -> detected.
    legal = compare(inc, cand, metric="legal_efficiency")
    assert legal.effect > 0.5
    assert legal.wins is True


def test_legal_metric_no_false_positive_when_nothing_improves():
    inc = _res(18.0, [1, 1, 1, 0, 0, 0, 0, 0])
    cand = _res(18.0, [1, 1, 1, 0, 0, 0, 0, 0])   # identical
    assert compare(inc, cand, metric="legal_efficiency").wins is False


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
