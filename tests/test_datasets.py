"""Tests for the ESICUP dataset loader (rltetris/datasets.py)."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rltetris.datasets import load_instance, instance_to_shape_defs


def test_albano_structure():
    inst = load_instance("albano")
    assert inst.name.lower() == "albano"
    # Real board is the 29000 x 4900 textile sheet.
    assert inst.board_width == 29000.0
    assert inst.board_height == 4900.0
    # 8 distinct pieces with the authoritative quantities from the XML.
    assert [p.quantity for p in inst.pieces] == [2, 2, 4, 4, 4, 4, 2, 2]
    assert inst.total_pieces == 24


def test_first_piece_matches_known_geometry():
    inst = load_instance("albano")
    p0 = inst.pieces[0]
    assert len(p0.vertices) == 14  # polygon1 has nVertices=14
    # Vertices recovered from chained segment start points.
    assert p0.vertices[:3] == [(0.0, 86.0), (966.0, 142.0), (1983.0, 0.0)]
    assert p0.orientations == [0.0, 180.0]


def test_shape_defs_expand_by_quantity():
    inst = load_instance("albano")
    defs = instance_to_shape_defs(inst)
    assert len(defs) == inst.total_pieces == 24
    # Each def is (points, color); points are integer tuples.
    pts, color = defs[0]
    assert len(color) == 3
    assert all(isinstance(c, tuple) and len(c) == 2 for c in pts)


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
