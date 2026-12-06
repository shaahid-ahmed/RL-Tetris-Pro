"""No-fit polygon (NFP) via Minkowski sum, built on Shapely primitives only.

Standalone module for the classical BLF baseline (SPEC_baseline.md, Decision 1).
Imports ONLY shapely -- no imports from env.py / reward.py / train.py / evaluate.py.

NFP(A, B) = A (+) (-B), the Minkowski sum of stationary A and the reflected mobile
B. Concave polygons (5 of the 8 Albano shapes) are handled by triangulate-and-filter
into convex parts, a convex-pair Minkowski sum, and a union.

Also provides the mandatory triangulation correctness gate (SPEC_baseline addition 1).
"""
from __future__ import annotations

from typing import Dict, List

from shapely.geometry import Polygon, MultiPoint
from shapely.ops import triangulate, unary_union
from shapely.affinity import scale


def clean(geom):
    """Return a valid version of geom (buffer(0) repairs sliver/union artifacts)."""
    if geom.is_empty:
        return geom
    if not geom.is_valid:
        geom = geom.buffer(0)
    return geom


def triangulate_filter(poly: Polygon) -> List[Polygon]:
    """Delaunay-triangulate poly's vertices and keep only triangles whose
    representative point lies inside poly.

    Delaunay triangulates the convex hull of the vertex set, so for a concave
    polygon it produces triangles that fill the concavities (outside poly); the
    centroid-inside filter drops exactly those, leaving a tiling of poly."""
    tris = triangulate(poly)
    return [t for t in tris if poly.contains(t.representative_point())]


def verify_triangulation(poly: Polygon, rel_tol: float = 1e-6) -> Dict:
    """Correctness gate (SPEC_baseline addition 1). The filtered triangles must
    (a) have areas summing to poly.area and (b) union to a geometry equal to poly
    (symmetric-difference area ~ 0). Returns raw errors + pass flags so the caller
    can report exact numbers, not just booleans."""
    tris = triangulate_filter(poly)
    area_sum = sum(t.area for t in tris)
    u = clean(unary_union(tris))
    symdiff = u.symmetric_difference(poly).area
    tol = rel_tol * poly.area
    return {
        "n_triangles": len(tris),
        "poly_area": poly.area,
        "triangle_area_sum": area_sum,
        "area_abs_err": abs(area_sum - poly.area),
        "symmetric_difference_area": symdiff,
        "tol": tol,
        "area_ok": abs(area_sum - poly.area) <= tol,
        "union_ok": symdiff <= tol,
    }


def _ring_pts(poly: Polygon):
    return list(poly.exterior.coords)[:-1]


def _convex_minkowski(a_pts, b_pts) -> Polygon:
    """Minkowski sum of two convex polygons = convex hull of pairwise vertex sums."""
    sums = [(ax + bx, ay + by) for (ax, ay) in a_pts for (bx, by) in b_pts]
    return MultiPoint(sums).convex_hull


def minkowski_sum(A: Polygon, B: Polygon) -> Polygon:
    """Minkowski sum A (+) B for arbitrary (incl. concave) simple polygons, via
    triangulate-filter -> convex-pair sums -> union."""
    parts = []
    tA = triangulate_filter(A)
    tB = triangulate_filter(B)
    for ta in tA:
        apts = _ring_pts(ta)
        for tb in tB:
            parts.append(_convex_minkowski(apts, _ring_pts(tb)))
    return clean(unary_union(parts))


def negate(B: Polygon) -> Polygon:
    """Reflect B through the origin: -B = {(-x, -y) : (x, y) in B}."""
    return scale(B, xfact=-1.0, yfact=-1.0, origin=(0, 0))


def nfp_local(A: Polygon, B: Polygon) -> Polygon:
    """No-fit polygon of stationary A and mobile B, both in LOCAL coordinates
    (B's reference point at the origin). NFP = A (+) (-B).

    Semantics: with A placed at the origin, translating B's reference point to a
    point in the *interior* of this NFP makes B overlap A; on the boundary they
    touch; outside they are disjoint. For A placed at absolute position p, the
    absolute NFP is this polygon translated by p (translation invariance)."""
    return minkowski_sum(A, negate(B))
