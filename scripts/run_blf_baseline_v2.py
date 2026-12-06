"""Driver for the classical NFP + BLF baseline v2 (0deg/180deg orientation choice).

Runs the extended correctness gate (both orientations, all 8 shapes) first, then
solves the 24-piece Albano instance with per-piece orientation choice. Reuses v1's
metric computation (`rltetris.blf.metrics`) so v1 and v2 numbers are defined
identically. Writes results/blf_baseline_v2.json; does NOT touch v1's result.
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rltetris.nfp import verify_triangulation
from rltetris import blf          # v1 (frozen) -- reused for metrics only
from rltetris import blf_v2

OUT = "results/blf_baseline_v2.json"
V1_UNION_BBOX = 73.66             # frozen v1 result (results/blf_baseline.json)
BEST_KNOWN_ANCHOR = 87.0          # illustrative only -- [unverified], see notes


def run_gate():
    """Extended correctness gate: verify triangulate-and-reconstruct on BOTH the
    0deg and 180deg copy of each of the 8 shapes."""
    _, shapes, _ = blf_v2.load_shape_variants()
    print("=== Extended NFP triangulation gate (8 shapes x {0deg,180deg}) ===", flush=True)
    per_shape = []
    all_pass = True
    for sid in sorted(shapes):
        sh = shapes[sid]
        row = {"shape_id": sid, "piece_id": sh["piece_id"], "symmetric_180": sh["symmetric"]}
        for o in (0, 180):
            r = verify_triangulation(sh["local"][o])
            ok = bool(r["area_ok"] and r["union_ok"])
            all_pass = all_pass and ok
            row[f"deg{o}"] = {"pass": ok, **r}
            print(f"  shape {sid} ({sh['piece_id']}) {o:>3}deg: {'PASS' if ok else 'FAIL'}  "
                  f"n_tri={r['n_triangles']}  area_err={r['area_abs_err']:.3e}  "
                  f"symdiff={r['symmetric_difference_area']:.3e}", flush=True)
        per_shape.append(row)
    sym = [f"{shapes[s]['piece_id']}" for s in sorted(shapes) if shapes[s]["symmetric"]]
    print(f"  180deg-symmetric shapes (180deg skipped): {sym if sym else 'none'}", flush=True)
    print(f"Gate: {'ALL PASS' if all_pass else 'FAILURE'}\n", flush=True)
    return {"all_pass": all_pass, "per_shape": per_shape, "symmetric_shapes": sym}


def main():
    os.makedirs("results", exist_ok=True)
    report = {"version": "v2 (0/180 orientation choice)", "nfp_correctness_gate": run_gate()}
    with open(OUT, "w") as f:                      # persist gate before placement
        json.dump(report, f, indent=2, default=str)

    if not report["nfp_correctness_gate"]["all_pass"]:
        print("GATE FAILED -- stopping before placement (per spec). Gate saved.", flush=True)
        return

    try:
        t0 = time.time()
        placed1, fail1, H, Lmax, _ = blf_v2.solve()
        solve_s = time.time() - t0
        placed2, fail2, _, _, _ = blf_v2.solve()

        c1 = [(p.label, p.orient, round(p.tx, 6), round(p.ty, 6)) for p in placed1]
        c2 = [(p.label, p.orient, round(p.tx, 6), round(p.ty, 6)) for p in placed2]
        deterministic = (c1 == c2) and (fail1 == fail2)

        m = blf.metrics(placed1, H)               # identical metric definitions as v1

        n_180 = sum(1 for p in placed1 if p.orient == 180)
        n_0 = sum(1 for p in placed1 if p.orient == 0)

        v2_ub = m["union_over_bbox_pct"]
        improvement_pts = v2_ub - V1_UNION_BBOX
        # Illustrative gap-closing vs an UNVERIFIED anchor.
        remaining_to_anchor = BEST_KNOWN_ANCHOR - v2_ub
        frac_gap_closed = (improvement_pts / (BEST_KNOWN_ANCHOR - V1_UNION_BBOX)
                           if BEST_KNOWN_ANCHOR > V1_UNION_BBOX else None)

        report.update({
            "solve_seconds": solve_s,
            "deterministic": deterministic,
            "failures": fail1,
            "strip_height": H,
            "board_length_bound": Lmax,
            "metrics": m,
            "orientation_usage": {"deg0": n_0, "deg180": n_180, "total": len(placed1)},
            "orientation_per_piece": [(p.label, p.orient) for p in placed1],
            "identity_check_union_eq_canonical": {
                "union_over_bbox_pct": m["union_over_bbox_pct"],
                "U_canonical_pct": m["U_canonical_pct"],
                "abs_diff": abs(m["union_over_bbox_pct"] - m["U_canonical_pct"]),
            },
            "comparison_union_over_bbox": {
                "random": {"valid": "0/24", "union_over_bbox": 17.08},
                "RL_100k": {"valid": "19/24", "union_over_bbox": 18.18},
                "do_nothing": {"valid": "24/24", "union_over_bbox": 18.87},
                "v1_fixed_0deg": {"valid": "24/24", "union_over_bbox": V1_UNION_BBOX},
                "v2_0_or_180": {"valid": f"{m['n_placed']}/24",
                                "union_over_bbox": v2_ub, "U_canonical": m["U_canonical_pct"]},
            },
            "gap_analysis": {
                "v2_minus_v1_pts": improvement_pts,
                "published_best_known_anchor": f"{BEST_KNOWN_ANCHOR} [UNVERIFIED illustrative]",
                "remaining_gap_to_anchor_pts": remaining_to_anchor,
                "illustrative_fraction_of_gap_closed": frac_gap_closed,
            },
            "placements": c1,
        })
        with open(OUT, "w") as f:
            json.dump(report, f, indent=2, default=str)

        # ---- printed report ----
        print("=== BLF v2 result (real Albano geometry) ===", flush=True)
        print(f"  placed        : {m['n_placed']}/24  valid={m['valid']}  "
              f"overlap_area={m['overlap_area']:.3e}  failures={fail1}", flush=True)
        print(f"  orientation   : 0deg={n_0}  180deg={n_180}", flush=True)
        print(f"  bbox          : {m['bbox']}  used_length={m['used_length']:.0f} "
              f"(perfect={m['total_piece_area']/H:.0f})", flush=True)
        print(f"  union/bbox    : {v2_ub:.2f}%", flush=True)
        print(f"  U_canonical   : {m['U_canonical_pct']:.2f}%  "
              f"(|union/bbox - U_canonical| = {abs(v2_ub-m['U_canonical_pct']):.2e})", flush=True)
        print(f"  U_strip       : {m['U_strip_pct']:.2f}%  [best-known unverified]", flush=True)
        print(f"  wall-clock    : {solve_s:.2f}s   deterministic(2 runs)={deterministic}", flush=True)

        print("\n=== Comparison (shared union/bbox axis) ===", flush=True)
        rows = [("random", "0/24", "17.08", "n/a (invalid)"),
                ("RL 100k (best)", "19/24", "18.18", "-"),
                ("do-nothing", "24/24", "18.87", "-"),
                ("v1 BLF (fixed 0deg)", "24/24", f"{V1_UNION_BBOX:.2f}", f"{V1_UNION_BBOX:.2f}"),
                ("v2 BLF (0/180)", f"{m['n_placed']}/24", f"{v2_ub:.2f}", f"{m['U_canonical_pct']:.2f}")]
        print(f"  {'method':<22}{'valid':<8}{'union/bbox':<12}{'U_canonical'}", flush=True)
        for r in rows:
            print(f"  {r[0]:<22}{r[1]:<8}{r[2]:<12}{r[3]}", flush=True)

        print(f"\n  v2 - v1 improvement: {improvement_pts:+.2f} pts", flush=True)
        print(f"  remaining gap to published ~{BEST_KNOWN_ANCHOR:.0f}% [UNVERIFIED]: "
              f"{remaining_to_anchor:.2f} pts  "
              f"(illustrative fraction of the v1->anchor gap closed: "
              f"{frac_gap_closed*100:.1f}%)", flush=True)
        print(f"\nWrote {OUT}", flush=True)

    except Exception as e:
        import traceback
        report["placement_error"] = f"{type(e).__name__}: {e}"
        with open(OUT, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print("\nPLACEMENT FAILED (gate results above are valid and saved):", flush=True)
        traceback.print_exc()


if __name__ == "__main__":
    main()
