"""Loader for ESICUP 2D-irregular nesting datasets (XML format).

Source: https://github.com/ESICUP/datasets/tree/main/2d_irregular

The repo's original 22 hardcoded polygons were a hand-transcription of the
`albano` instance (SPEC section 3 / README's `albano_2007-05-15`). This module
loads the *real* instance from its XML so the pieces are exact and other ESICUP
instances can be loaded too.

Per the project decision (PLAN.md open question #5): we use the true albano
**pieces**, but keep the existing bounding-box-minimization objective and scaled
canvas rather than the benchmark's fixed-board strip-packing objective. As a
consequence, utilization numbers produced here are **not** comparable to
published albano results -- that mismatch is intentional and documented.

ESICUP XML layout used here:
    <nesting>
      <problem>
        <boards><piece id=".." quantity=".."><component idPolygon="polygon0"/></piece></boards>
        <lot><piece id=".." quantity="k"><orientation>..</orientation>
             <component idPolygon="polygonX"/></piece> ...</lot>
      </problem>
      <polygons>
        <polygon id="polygonX" nVertices="m"><lines>
          <segment n=".." x0=".." y0=".." x1=".." y1=".."/> ...
        </lines></polygon>
        ... (also contains nfp*/ifp* helper polygons, which we ignore by only
             keeping ids referenced by <problem> pieces) ...
      </polygons>
    </nesting>

Vertices are recovered as the ``(x0, y0)`` start point of each chained segment.
"""

from __future__ import annotations

import colorsys
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

Point = Tuple[float, float]
Color = Tuple[int, int, int]
ShapeDef = Tuple[List[Point], Color]

_NS = {"n": "http://www.fe.up.pt/~esicup/nesting.xsd"}

# Default location of the bundled albano instance.
_DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


@dataclass
class PieceSpec:
    """One distinct piece: its polygon, quantity, and allowed orientations."""
    piece_id: str
    polygon_id: str
    quantity: int
    vertices: List[Point]
    orientations: List[float] = field(default_factory=lambda: [0.0])


@dataclass
class Instance:
    """A parsed nesting instance."""
    name: str
    board_vertices: List[Point]
    board_width: float
    board_height: float
    pieces: List[PieceSpec]

    @property
    def total_pieces(self) -> int:
        return sum(p.quantity for p in self.pieces)


def _polygon_vertices(poly_elem: ET.Element) -> List[Point]:
    segs = poly_elem.findall("n:lines/n:segment", _NS)
    # Preserve document order (segment @n is 1-based and sequential in practice,
    # but sort defensively to be safe).
    segs.sort(key=lambda s: int(s.get("n", "0")))
    return [(float(s.get("x0")), float(s.get("y0"))) for s in segs]


def parse_esicup_xml(path: str) -> Instance:
    """Parse an ESICUP 2D-irregular XML file into an :class:`Instance`.

    Only the polygons referenced by the ``<problem>`` board and lot pieces are
    kept; the precomputed no-fit / inner-fit helper polygons are ignored.
    """
    tree = ET.parse(path)
    root = tree.getroot()

    name_elem = root.find("n:name", _NS)
    name = name_elem.text.strip() if name_elem is not None and name_elem.text else os.path.basename(path)

    # Map every polygon id -> vertices (search anywhere; we filter by reference).
    poly_verts: Dict[str, List[Point]] = {}
    for poly in root.iter("{%s}polygon" % _NS["n"]):
        pid = poly.get("id")
        if pid is not None:
            poly_verts[pid] = _polygon_vertices(poly)

    problem = root.find("n:problem", _NS)
    if problem is None:
        raise ValueError(f"{path}: no <problem> element")

    # Board (stock sheet).
    board_piece = problem.find("n:boards/n:piece", _NS)
    board_comp = board_piece.find("n:component", _NS)
    board_id = board_comp.get("idPolygon")
    board_verts = poly_verts[board_id]
    bx = [v[0] for v in board_verts]
    by = [v[1] for v in board_verts]
    board_w, board_h = max(bx) - min(bx), max(by) - min(by)

    # Lot pieces.
    pieces: List[PieceSpec] = []
    for piece in problem.findall("n:lot/n:piece", _NS):
        comp = piece.find("n:component", _NS)
        polygon_id = comp.get("idPolygon")
        quantity = int(piece.get("quantity", "1"))
        orientations = [
            float(e.get("angle", "0"))
            for e in piece.findall("n:orientation/n:enumeration", _NS)
        ] or [0.0]
        pieces.append(
            PieceSpec(
                piece_id=piece.get("id"),
                polygon_id=polygon_id,
                quantity=quantity,
                vertices=poly_verts[polygon_id],
                orientations=orientations,
            )
        )

    return Instance(
        name=name,
        board_vertices=board_verts,
        board_width=board_w,
        board_height=board_h,
        pieces=pieces,
    )


def _distinct_colors(n: int) -> List[Color]:
    """Deterministic, visually distinct RGB colors (the XML carries none)."""
    colors: List[Color] = []
    for i in range(n):
        h = (i / max(1, n))
        r, g, b = colorsys.hsv_to_rgb(h, 0.85, 1.0)
        colors.append((int(r * 255), int(g * 255), int(b * 255)))
    return colors


def instance_to_shape_defs(instance: Instance) -> List[ShapeDef]:
    """Expand an instance into ``(points, color)`` shape defs (one per physical
    piece, repeated by quantity) -- the format consumed by the env's ``Polygon``.

    Coordinates are returned in the instance's native units; the env applies its
    own ``POINT_SCALE``. Each distinct piece gets a stable color.
    """
    palette = _distinct_colors(len(instance.pieces))
    defs: List[ShapeDef] = []
    for spec, color in zip(instance.pieces, palette):
        int_pts = [(int(round(x)), int(round(y))) for x, y in spec.vertices]
        for _ in range(spec.quantity):
            defs.append((int_pts, color))
    return defs


def load_instance(name: str = "albano", data_root: Optional[str] = None) -> Instance:
    """Load a bundled ESICUP instance by name (expects ``<root>/<name>/<name>.xml``)."""
    root = data_root or _DATA_ROOT
    path = os.path.join(root, name, f"{name}.xml")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset '{name}' not found at {path}. "
            f"Download it from https://github.com/ESICUP/datasets/tree/main/2d_irregular/{name}"
        )
    return parse_esicup_xml(path)


def load_albano_shape_defs() -> List[ShapeDef]:
    """Convenience: the real albano pieces as env-ready shape defs."""
    return instance_to_shape_defs(load_instance("albano"))
