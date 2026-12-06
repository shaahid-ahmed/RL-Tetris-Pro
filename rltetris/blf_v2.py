"""Bottom-left-fill nesting, v2: per-piece 0deg / 180deg orientation choice.

Follow-up scoped in SPEC_baseline.md Decision 4. Built ALONGSIDE v1 -- this module
imports v1 (`rltetris.blf`) and the NFP core (`rltetris.nfp`) but modifies neither,
and writes a separate result file. v1 (fixed 0deg, 73.66%) remains the frozen
baseline. No RL-path imports.

Decisions for v2 (stated before placement logic):

1. Orientation-selection rule (LOCAL greedy, no lookahead). Pieces are placed in
   the SAME fixed decreasing-area order as v1. For each piece, the feasible region
   and its best (lexicographically minimal x, then y) position are computed under
   BOTH 0deg and 180deg, and the piece is placed in whichever orientation yields the
   smaller (more bottom-left) position; exact (x, y) ties prefer 0deg. This is a
   greedy per-piece decision that does NOT look ahead to how the choice affects later
   pieces -- it is a local heuristic, not a claim of joint optimality (consistent
   with v1's greedy character).

2. Symmetry check. Before doubling NFP work for a shape, test whether its 180deg
   copy is geometrically equal to its 0deg copy after bbox-normalization
   (symmetric-difference area ~ 0). If so the two orientations are NFP-equivalent and
   180deg is skipped for that shape. Which of the 8 shapes this applies to is
   reported by the driver.

3. Correctness gate is extended to the 180deg copy of every shape (see the driver),
   reusing v1's triangulate-and-reconstruct verification.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from shapely.affinity import translate, rotate

from rltetris.datasets import load_instance
from rltetris.nfp import nfp_local, clean
from rltetris.blf import min_xy_vertex  # reused unchanged from v1

ORIENTATIONS = (0, 180)


@dataclass
class PlacedV2:
    shape_id: int
    label: str
    orient: int
    tx: float
    ty: float
    poly_abs: Polygon      # consumed by blf.metrics (needs .poly_abs, .area)
    area: float


def _normalize(poly: Polygon) -> Polygon:
    minx, miny, _, _ = poly.bounds
    return translate(poly, xoff=-minx, yoff=-miny)


def load_shape_variants():
    """Return (instance, shapes, physical). ``shapes[sid]`` holds both orientation
    variants (each normalized to bbox-min origin), a symmetry flag, and area."""
    inst = load_instance("albano")
    shapes: Dict[int, Dict] = {}
    physical: List[Dict] = []
    for sid, spec in enumerate(inst.pieces):
        base = clean(Polygon(spec.vertices))
        l0 = _normalize(base)
        l180 = _normalize(rotate(base, 180, origin=(0, 0)))
        symmetric = l0.symmetric_difference(l180).area <= 1e-6 * l0.area
        shapes[sid] = {
            "piece_id": spec.piece_id,
            "local": {0: l0, 180: l180},
            "symmetric": bool(symmetric),
            "area": l0.area,
        }
        for copy in range(spec.quantity):
            physical.append({"shape_id": sid, "label": f"{spec.piece_id}#{copy}", "area": l0.area})
    return inst, shapes, physical


def solve(strip_height: Optional[float] = None, lmax: Optional[float] = None):
    """v2 BLF with per-piece 0/180 orientation choice. Returns
    (placed, failures, H, Lmax, shapes)."""
    inst, shapes, physical = load_shape_variants()
    H = inst.board_height if strip_height is None else strip_height
    Lmax = inst.board_width if lmax is None else lmax

    order = sorted(
        range(len(physical)),
        key=lambda i: (-physical[i]["area"], physical[i]["shape_id"], physical[i]["label"]),
    )

    # NFP cache keyed by (stationary shape+orient, mobile shape+orient).
    nfp_cache: Dict[Tuple[int, int, int, int], Polygon] = {}

    def get_nfp(sid_s: int, o_s: int, sid_m: int, o_m: int) -> Polygon:
        k = (sid_s, o_s, sid_m, o_m)
        if k not in nfp_cache:
            nfp_cache[k] = nfp_local(shapes[sid_s]["local"][o_s], shapes[sid_m]["local"][o_m])
        return nfp_cache[k]

    placed: List[PlacedV2] = []
    failures: List[str] = []

    for oi in order:
        pc = physical[oi]
        sid = pc["shape_id"]
        candidate_orients = [0] if shapes[sid]["symmetric"] else list(ORIENTATIONS)

        best_key: Optional[Tuple[float, float, int]] = None
        best_place: Optional[Tuple[float, float, int]] = None
        for o in candidate_orients:
            local = shapes[sid]["local"][o]
            w, h = local.bounds[2], local.bounds[3]
            if h > H:
                continue
            ifp = box(0.0, 0.0, max(0.0, Lmax - w), max(0.0, H - h))
            forbidden = [
                translate(get_nfp(pp.shape_id, pp.orient, sid, o), xoff=pp.tx, yoff=pp.ty)
                for pp in placed
            ]
            region = ifp.difference(clean(unary_union(forbidden))) if forbidden else ifp
            v = min_xy_vertex(region)
            if v is None:
                continue
            # Lexicographic (x, y, orient-rank); 0deg (rank 0) wins exact ties.
            key = (v[0], v[1], 0 if o == 0 else 1)
            if best_key is None or key < best_key:
                best_key = key
                best_place = (v[0], v[1], o)

        if best_place is None:
            failures.append(pc["label"])
            continue
        tx, ty, o = best_place
        local = shapes[sid]["local"][o]
        placed.append(PlacedV2(
            shape_id=sid, label=pc["label"], orient=o, tx=tx, ty=ty,
            poly_abs=translate(local, xoff=tx, yoff=ty), area=local.area,
        ))

    return placed, failures, H, Lmax, shapes
