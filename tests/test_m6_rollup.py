"""Milestone 6 tests: session rollup aggregation + artifact generation."""

from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rltetris.rollup import build_rollup, generate


def _write_registry(path, variants, baseline_eff=23.36, baseline_std=0.99, stop="patience"):
    recs = [{
        "record": "session_start",
        "incumbent_name": "cubed",
        "incumbent_metrics": {"packing_efficiency": baseline_eff,
                              "packing_efficiency_std": baseline_std},
    }]
    for i, (decision, eff) in enumerate(variants):
        recs.append({
            "record": "variant",
            "variant_id": f"v{i:03d}_util_exponent",
            "axis": "util_exponent",
            "decision": decision,
            "hypothesis": "test",
            "reward_config": {"util_exponent": 3.0 + i},
            "metrics": {"packing_efficiency": eff, "packing_efficiency_std": 0.5},
        })
    recs.append({"record": "session_end", "stop_reason": stop})
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def test_rollup_finds_best_accepted():
    with tempfile.TemporaryDirectory() as d:
        reg = os.path.join(d, "r.jsonl")
        _write_registry(reg, [("reject", 22.0), ("accept", 28.0), ("reject", 40.0)])
        r = build_rollup(reg, sigma=2.0)
        # Best is the ACCEPTED 28.0, not the rejected 40.0.
        assert r.best_efficiency == 28.0
        assert r.best_variant_id == "v001_util_exponent"
        assert r.n_variants == 3 and r.n_accepted == 1
        assert r.improvement == 28.0 - 23.36
        assert r.beat_baseline is True


def test_rollup_no_accept_defaults_to_baseline():
    with tempfile.TemporaryDirectory() as d:
        reg = os.path.join(d, "r.jsonl")
        _write_registry(reg, [("reject", 22.0), ("reject", 23.0)])
        r = build_rollup(reg)
        assert r.best_variant_id is None
        assert r.best_efficiency == r.baseline_efficiency
        assert r.beat_baseline is False


def test_generate_writes_artifacts():
    with tempfile.TemporaryDirectory() as d:
        reg = os.path.join(d, "r.jsonl")
        _write_registry(reg, [("reject", 22.0), ("accept", 30.0), ("degenerate", 5.0),
                              ("error", 0.0)])
        out = generate(reg, out_dir=d, sigma=2.0)
        assert os.path.exists(out["summary_md"])
        with open(out["summary_md"]) as f:
            md = f.read()
        assert "Session Summary" in md and "Caveats" in md
        assert "v001_util_exponent" in md  # the winning variant id
        # Plot is best-effort; if matplotlib present it must be a real file.
        if out["plot_png"] is not None:
            assert os.path.exists(out["plot_png"]) and os.path.getsize(out["plot_png"]) > 0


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
