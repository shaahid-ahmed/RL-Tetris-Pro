"""Milestone 5 tests: degeneracy / reward-gaming detectors."""

from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rltetris.evaluate import EvalResult
from rltetris.detectors import (
    DetectorConfig,
    DegenerateInputs,
    run_detectors,
    detect_numeric_blowup,
    detect_validity_collapse,
    detect_overlap_gap,
    detect_policy_collapse,
    detect_efficiency_regression,
)


def _res(eff=23.0, std=0.5, validity=1.0, gap=0.0, init_bbox=1000.0, compaction=0.3):
    return EvalResult(
        reward_config={}, n_seeds=8,
        packing_efficiency=eff, space_utilization=eff, bbox_area=700.0,
        validity_rate=validity, placement_time=0.1,
        packing_efficiency_std=std, space_utilization_std=std,
        overlap_gap_max=gap, per_seed_efficiency=[eff] * 8,
        initial_bbox_area=init_bbox, compaction_ratio=compaction,
    )


CFG = DetectorConfig()


def test_healthy_variant_flags_nothing():
    inp = DegenerateInputs(candidate=_res(), incumbent=_res())
    assert run_detectors(inp, CFG) == []


def test_numeric_blowup():
    inp = DegenerateInputs(candidate=_res(eff=float("nan")))
    assert detect_numeric_blowup(inp, CFG) is not None
    inp2 = DegenerateInputs(candidate=_res(eff=float("inf")))
    assert detect_numeric_blowup(inp2, CFG) is not None
    assert detect_numeric_blowup(DegenerateInputs(candidate=_res()), CFG) is None


def test_validity_collapse():
    assert detect_validity_collapse(DegenerateInputs(candidate=_res(validity=0.5)), CFG) is not None
    assert detect_validity_collapse(DegenerateInputs(candidate=_res(validity=1.0)), CFG) is None


def test_overlap_gap_integrity_guard():
    # Nonzero gap in a collision-free env => bug/gaming.
    assert detect_overlap_gap(DegenerateInputs(candidate=_res(gap=5.0)), CFG) is not None
    assert detect_overlap_gap(DegenerateInputs(candidate=_res(gap=0.0)), CFG) is None


def test_policy_collapse_via_compaction():
    # Barely compacted -> collapse.
    assert detect_policy_collapse(DegenerateInputs(candidate=_res(compaction=0.0)), CFG) is not None
    # Healthy compaction -> fine.
    assert detect_policy_collapse(DegenerateInputs(candidate=_res(compaction=0.3)), CFG) is None
    # Unknown initial bbox (stub/legacy) -> not assessable -> None even at 0.
    unknown = _res(compaction=0.0, init_bbox=0.0)
    assert detect_policy_collapse(DegenerateInputs(candidate=unknown), CFG) is None


def test_efficiency_regression():
    inc = _res(eff=23.36, std=0.5)
    # Markedly worse than incumbent -> regression.
    bad = _res(eff=10.0, std=0.5)
    assert detect_efficiency_regression(DegenerateInputs(candidate=bad, incumbent=inc), CFG) is not None
    # Slightly worse (within band) -> not a regression.
    mild = _res(eff=23.0, std=0.5)
    assert detect_efficiency_regression(DegenerateInputs(candidate=mild, incumbent=inc), CFG) is None
    # No incumbent -> cannot assess.
    assert detect_efficiency_regression(DegenerateInputs(candidate=bad, incumbent=None), CFG) is None


def test_run_detectors_collects_multiple():
    # Both invalid AND collapsed AND regressed.
    inc = _res(eff=23.36, std=0.5)
    cand = _res(eff=1.0, std=0.5, validity=0.3, gap=9.0, compaction=0.0)
    sigs = run_detectors(DegenerateInputs(candidate=cand, incumbent=inc), CFG)
    assert len(sigs) >= 3
    joined = " ".join(sigs)
    assert "validity_collapse" in joined
    assert "policy_collapse" in joined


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
