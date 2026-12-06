"""Bottom-left-fill (BLF) nesting on the real Albano instance (SPEC_baseline.md).

Standalone classical baseline. Imports ONLY shapely, rltetris.datasets, and
rltetris.nfp -- nothing from the RL path (env.py / reward.py / train.py /
evaluate.py).

Design (per approved SPEC_baseline.md):
- Decision 2: pieces ordered by DECREASING area, ties by (shape_id, label).
- Decision 3: each piece placed at the feasible position minimizing (x, then y),
  where feasibility is against the union of ALL placed pieces' NFPs jointly,
  intersected with the inner-fit region (piece fully inside the strip).
- Decision 4: fixed orientation (0 deg) -- no rotation in this version.
Fully deterministic (no RNG; deterministic ordering + lexicographic tie-break).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from shapely.affinity import translate

from rltetris.datasets import load_instance
from rltetris.nfp import nfp_local, clean


@dataclass
class PlacedPiece:
    order_index: int
    shape_id: int
    label: str
    tx: float
    ty: float
    poly_abs: Polygon
    area: float


def load_local_pieces():
    """Load the 24 physical Albano pieces (native XML units), each normalized so
    its bounding-box-min corner sits at the origin. Returns (pieces, board_w,
    board_h). Rotation is NOT applied (Decision 4)."""
    inst = load_instance("albano")
    pieces: List[Dict] = []
    for sid, spec in enumerate(inst.pieces):
        p = clean(Polygon(spec.vertices))
        minx, miny, maxx, maxy = p.bounds
        local = translate(p, xoff=-minx, yoff=-miny)
        b = local.bounds
        for copy in range(spec.quantity):
            pieces.append({
                "shape_id": sid,
                "label": f"{spec.piece_id}#{copy}",
                "local": local,
                "area": local.area,
                "w": b[2],
                "h": b[3],
            })
    return pieces, inst.board_width, inst.board_height


def _poly_parts(geom) -> List[Polygon]:
    """Flatten a geometry into its constituent Polygon parts, recursing through
    MultiPolygon / GeometryCollection. Non-areal parts (lines/points) are dropped."""
    if geom.is_empty:
        return []
    gt = geom.geom_type
    if gt == "Polygon":
        return [geom]
    if gt in ("MultiPolygon", "GeometryCollection"):
        out: List[Polygon] = []
        for g in geom.geoms:
            out.extend(_poly_parts(g))
        return out
    return []


def min_xy_vertex(region) -> Optional[Tuple[float, float]]:
    """Lexicographically-minimal (x, then y) vertex over the feasible region.

    SPEC_baseline addition 2: iterate EVERY constituent polygon's exterior ring
    AND all interior rings (holes) of a MultiPolygon/GeometryCollection result --
    never assume single-polygon, single-ring topology."""
    best: Optional[Tuple[float, float]] = None
    for poly in _poly_parts(region):
        rings = [poly.exterior] + list(poly.interiors)
        for ring in rings:
            for (x, y) in ring.coords:
                if best is None or (x, y) < best:
                    best = (x, y)
    return best


def solve(strip_height: Optional[float] = None, lmax: Optional[float] = None):
    """Run BLF construction. Returns (placed, failures, H, Lmax).

    strip_height defaults to the Albano board height (4900, the fixed strip
    width); lmax defaults to the board length (29000, only used to bound the
    otherwise-open feasible region)."""
    pieces, board_w, board_h = load_local_pieces()
    H = board_h if strip_height is None else strip_height
    Lmax = board_w if lmax is None else lmax

    local_by_sid: Dict[int, Polygon] = {}
    for p in pieces:
        local_by_sid.setdefault(p["shape_id"], p["local"])

    order = sorted(
        range(len(pieces)),
        key=lambda i: (-pieces[i]["area"], pieces[i]["shape_id"], pieces[i]["label"]),
    )

    # Cache NFP between LOCAL shapes; absolute NFP = local NFP translated by the
    # stationary piece's position (NFP translation invariance).
    nfp_cache: Dict[Tuple[int, int], Polygon] = {}

    def get_nfp_local(sid_stationary: int, sid_mobile: int) -> Polygon:
        key = (sid_stationary, sid_mobile)
        if key not in nfp_cache:
            nfp_cache[key] = nfp_local(local_by_sid[sid_stationary], local_by_sid[sid_mobile])
        return nfp_cache[key]

    placed: List[PlacedPiece] = []
    failures: List[str] = []

    for oi in order:
        pc = pieces[oi]
        w, h = pc["w"], pc["h"]
        if h > H:
            failures.append(pc["label"])
            continue
        # Inner-fit region: piece fully inside the strip [0,Lmax] x [0,H].
        ifp = box(0.0, 0.0, max(0.0, Lmax - w), max(0.0, H - h))
        # Forbidden = union of every placed piece's NFP interior (joint).
        forbidden = [
            translate(get_nfp_local(pp.shape_id, pc["shape_id"]), xoff=pp.tx, yoff=pp.ty)
            for pp in placed
        ]
        region = ifp.difference(clean(unary_union(forbidden))) if forbidden else ifp
        v = min_xy_vertex(region)
        if v is None:
            failures.append(pc["label"])
            continue
        tx, ty = v
        placed.append(PlacedPiece(
            order_index=oi, shape_id=pc["shape_id"], label=pc["label"],
            tx=tx, ty=ty, poly_abs=translate(pc["local"], xoff=tx, yoff=ty),
            area=pc["area"],
        ))

    return placed, failures, H, Lmax


def metrics(placed: List[PlacedPiece], H: float) -> Dict:
    """Compute the report metrics (SPEC_baseline Decision 5). For a collision-free
    layout union_area == total piece area, so union/bbox == U_canonical."""
    polys = [p.poly_abs for p in placed]
    total_area = float(sum(p.area for p in placed))
    u = unary_union(polys)
    union_area = float(u.area)
    minx, miny, maxx, maxy = u.bounds
    bbox_area = (maxx - minx) * (maxy - miny)
    overlap_area = total_area - union_area  # ~0 iff valid
    used_length = maxx - minx
    strip_area = H * used_length
    return {
        "n_placed": len(placed),
        "total_piece_area": total_area,
        "union_area": union_area,
        "overlap_area": overlap_area,
        "valid": overlap_area <= 1e-6 * total_area,
        "bbox": [minx, miny, maxx, maxy],
        "bbox_area": bbox_area,
        "used_length": used_length,
        "strip_height": H,
        "union_over_bbox_pct": union_area / bbox_area * 100.0 if bbox_area > 0 else 0.0,
        "U_canonical_pct": total_area / bbox_area * 100.0 if bbox_area > 0 else 0.0,
        "U_strip_pct": total_area / strip_area * 100.0 if strip_area > 0 else 0.0,
    }
