"""Driver for the classical NFP + bottom-left-fill Albano baseline (SPEC_baseline.md).

Order of operations (per approved spec + additions):
  1. NFP triangulation correctness gate on the 8 distinct shapes -- reported and
     persisted BEFORE any NFP/placement is computed. If any shape fails, stop.
  2. Solve the 24-piece instance (twice, for a determinism check).
  3. Report utilization (union/bbox, U_canonical, U_strip), the comparison table
     against random / RL / do-nothing, wall-clock time, and determinism.

Writes results/blf_baseline.json. Touches no RL code.
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shapely.geometry import Polygon

from rltetris.datasets import load_instance
from rltetris.nfp import verify_triangulation, clean
from rltetris import blf

OUT = "results/blf_baseline.json"


def run_gate():
    inst = load_instance("albano")
    print("=== NFP triangulation correctness gate (8 distinct shapes) ===", flush=True)
    per_shape = []
    all_pass = True
    for sid, spec in enumerate(inst.pieces):
        poly = clean(Polygon(spec.vertices))
        r = verify_triangulation(poly)
        ok = bool(r["area_ok"] and r["union_ok"])
        all_pass = all_pass and ok
        per_shape.append({"shape_id": sid, "piece_id": spec.piece_id, "pass": ok, **r})
        print(f"  shape {sid} ({spec.piece_id}): {'PASS' if ok else 'FAIL'}  "
              f"n_tri={r['n_triangles']}  area_err={r['area_abs_err']:.3e}  "
              f"symdiff={r['symmetric_difference_area']:.3e}  (tol={r['tol']:.3e})", flush=True)
    print(f"NFP gate: {'ALL PASS' if all_pass else 'FAILURE'}\n", flush=True)
    return {"all_pass": all_pass, "per_shape": per_shape}


def main():
    os.makedirs("results", exist_ok=True)
    report = {"nfp_correctness_gate": run_gate()}
    # Persist the gate immediately so it is on disk even if placement later fails.
    with open(OUT, "w") as f:
        json.dump(report, f, indent=2, default=str)

    if not report["nfp_correctness_gate"]["all_pass"]:
        print("NFP GATE FAILED -- stopping before placement (per spec). "
              "Gate results are informative on their own and are saved.", flush=True)
        return

    try:
        t0 = time.time()
        placed1, fail1, H, Lmax = blf.solve()
        solve_s = time.time() - t0
        placed2, fail2, _, _ = blf.solve()

        c1 = [(p.label, round(p.tx, 6), round(p.ty, 6)) for p in placed1]
        c2 = [(p.label, round(p.tx, 6), round(p.ty, 6)) for p in placed2]
        deterministic = (c1 == c2) and (fail1 == fail2)

        m = blf.metrics(placed1, H)

        # Existing project numbers (union/bbox axis) for the comparison table.
        baselines = {
            "random":      {"valid": "0/24",  "union_over_bbox": 17.08, "src": "r4_gate_corrected.json"},
            "RL_100k":     {"valid": "19/24", "union_over_bbox": 18.18, "src": "r4_gate_corrected.json"},
            "do_nothing":  {"valid": "24/24", "union_over_bbox": 18.87, "src": "do_nothing_baseline.json"},
        }
        classical = {"valid": f"{m['n_placed']}/24",
                     "union_over_bbox": m["union_over_bbox_pct"],
                     "U_canonical": m["U_canonical_pct"]}

        report.update({
            "solve_seconds": solve_s,
            "deterministic": deterministic,
            "failures": fail1,
            "strip_height": H,
            "board_length_bound": Lmax,
            "metrics": m,
            "identity_check_union_eq_canonical": {
                "union_over_bbox_pct": m["union_over_bbox_pct"],
                "U_canonical_pct": m["U_canonical_pct"],
                "abs_diff": abs(m["union_over_bbox_pct"] - m["U_canonical_pct"]),
            },
            "comparison_union_over_bbox": {**baselines, "classical_nfp_blf": classical},
            "placements": c1,
            "notes": {
                "best_known_albano_utilization": "[unverified] literature suggests high-80s%; confirm via ESICUP",
                "rotation": "fixed 0deg (Decision 4); 0/180 is the first follow-up [cost unverified]",
                "U_strip_convention": "total piece area / (strip_height * used_length); strip_height fixed at board height 4900",
            },
        })
        with open(OUT, "w") as f:
            json.dump(report, f, indent=2, default=str)

        # ---- printed report ----
        print("=== BLF placement result (real Albano geometry, native units) ===", flush=True)
        print(f"  pieces placed : {m['n_placed']}/24  valid={m['valid']}  "
              f"overlap_area={m['overlap_area']:.3e}  failures={fail1}", flush=True)
        print(f"  bbox          : {m['bbox']}  bbox_area={m['bbox_area']:.0f}", flush=True)
        print(f"  used length   : {m['used_length']:.0f}  (strip height {H:.0f}, perfect-pack length "
              f"{m['total_piece_area']/H:.0f})", flush=True)
        print(f"  union/bbox    : {m['union_over_bbox_pct']:.2f}%", flush=True)
        print(f"  U_canonical   : {m['U_canonical_pct']:.2f}%   "
              f"(identity |union/bbox - U_canonical| = "
              f"{abs(m['union_over_bbox_pct']-m['U_canonical_pct']):.2e})", flush=True)
        print(f"  U_strip       : {m['U_strip_pct']:.2f}%   [literature-comparable; best-known unverified]", flush=True)
        print(f"  wall-clock    : {solve_s:.2f}s   deterministic(2 runs)={deterministic}", flush=True)

        print("\n=== Comparison on the shared union/bbox axis ===", flush=True)
        print(f"  {'method':<20} {'valid':<7} {'union/bbox':<12} {'U_canonical'}", flush=True)
        print(f"  {'random':<20} {'0/24':<7} {'17.08':<12} {'n/a (invalid)'}", flush=True)
        print(f"  {'RL 100k (best)':<20} {'19/24':<7} {'18.18':<12} {'-'}", flush=True)
        print(f"  {'do-nothing':<20} {'24/24':<7} {'18.87':<12} {'-'}", flush=True)
        print(f"  {'classical NFP+BLF':<20} {classical['valid']:<7} "
              f"{m['union_over_bbox_pct']:<12.2f} {m['U_canonical_pct']:.2f}", flush=True)
        print(f"\nWrote {OUT}", flush=True)

    except Exception as e:
        import traceback
        report["placement_error"] = f"{type(e).__name__}: {e}"
        with open(OUT, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print("\nPLACEMENT FAILED (NFP gate results above are still valid and saved):", flush=True)
        traceback.print_exc()


if __name__ == "__main__":
    main()
