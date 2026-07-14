"""Single source of truth for the fixed 22-polygon problem instance.

These are the exact hand-typed shapes previously duplicated inside
`_create_polygons()` in both `gym_env.py` and `model_ppo.py` (SPEC section 1.2).
They are the only problem instance that exists in the repo -- the README's
`albano_2007-05-15` dataset is not present (SPEC section 3), so all results are
specific to this instance.

Each entry is ``(points, color)`` where ``points`` is a list of raw ``(x, y)``
integer vertices and ``color`` is an RGB tuple used only for rendering the
observation image.
"""

from __future__ import annotations

from typing import List, Tuple

Point = Tuple[int, int]
Color = Tuple[int, int, int]
ShapeDef = Tuple[List[Point], Color]

# Raw vertex coordinates copied verbatim from the legacy `_create_polygons()`.
POLYGON_DEFS: List[ShapeDef] = [
    ([(0, 86), (966, 142), (1983, 0), (2185, 238), (2734, 217), (3000, 767), (2819, 900), (2819, 1360), (3000, 1493), (2734, 2043), (2185, 2022), (1983, 2260), (966, 2118), (0, 2174)], (255, 0, 0)),
    ([(0, 86), (966, 142), (1983, 0), (2185, 238), (2734, 217), (3000, 767), (2819, 900), (2819, 1360), (3000, 1493), (2734, 2043), (2185, 2022), (1983, 2260), (966, 2118), (0, 2174)], (0, 255, 0)),
    ([(0, 0), (3034, 0), (3034, 261), (0, 261)], (0, 0, 255)),
    ([(0, 0), (3034, 0), (3034, 261), (0, 261)], (255, 255, 0)),
    ([(74, 0), (870, 119), (1666, 0), (1740, 125), (870, 305), (0, 125)], (255, 0, 255)),
    ([(74, 0), (870, 119), (1666, 0), (1740, 125), (870, 305), (0, 125)], (0, 255, 255)),
    ([(74, 0), (870, 119), (1666, 0), (1740, 125), (870, 305), (0, 125)], (255, 128, 0)),
    ([(74, 0), (870, 119), (1666, 0), (1740, 125), (870, 305), (0, 125)], (128, 0, 255)),
    ([(0, 173), (1761, 0), (2183, 650), (2183, 1010), (1761, 1660), (0, 1487)], (128, 128, 128)),
    ([(0, 173), (1761, 0), (2183, 650), (2183, 1010), (1761, 1660), (0, 1487)], (255, 255, 255)),
    ([(0, 173), (1761, 0), (2183, 650), (2183, 1010), (1761, 1660), (0, 1487)], (0, 128, 0)),
    ([(0, 173), (1761, 0), (2183, 650), (2183, 1010), (1761, 1660), (0, 1487)], (255, 128, 128)),
    ([(0, 0), (411, 65), (800, 0), (1189, 65), (1600, 0), (1500, 368), (800, 286), (100, 368)], (128, 255, 128)),
    ([(0, 0), (411, 65), (800, 0), (1189, 65), (1600, 0), (1500, 368), (800, 286), (100, 368)], (255, 0, 128)),
    ([(0, 0), (411, 65), (800, 0), (1189, 65), (1600, 0), (1500, 368), (800, 286), (100, 368)], (128, 0, 255)),
    ([(0, 0), (411, 65), (800, 0), (1189, 65), (1600, 0), (1500, 368), (800, 286), (100, 368)], (255, 255, 128)),
    ([(0, 0), (936, 0), (936, 659), (0, 659)], (0, 255, 255)),
    ([(0, 0), (936, 0), (936, 659), (0, 659)], (128, 255, 255)),
    ([(0, 0), (936, 0), (936, 659), (0, 659)], (255, 128, 255)),
    ([(0, 0), (936, 0), (936, 659), (0, 659)], (255, 255, 0)),
    ([(56, 73), (1066, 143), (1891, 0), (2186, 288), (2573, 241), (2676, 926), (2594, 1366), (0, 1366)], (0, 128, 255)),
    ([(56, 73), (1066, 143), (1891, 0), (2186, 288), (2573, 241), (2676, 926), (2594, 1366), (0, 1366)], (128, 255, 0)),
    ([(0, 0), (2499, 0), (2705, 387), (2622, 934), (2148, 967), (1920, 1152), (1061, 1059), (0, 1125)], (255, 0, 0)),
]

# Scale factor applied to raw coordinates, matching the legacy `Polygon` class.
POINT_SCALE = 0.05

NUM_POLYGONS = len(POLYGON_DEFS)


def default_shape_defs() -> List[ShapeDef]:
    """Resolve the working problem instance.

    Prefers the *real* albano instance loaded from ``data/albano/albano.xml``
    (24 pieces: 8 distinct polygons with quantities 2,2,4,4,4,4,2,2). Falls back
    to the hand-transcribed :data:`POLYGON_DEFS` above if the dataset file is
    absent, so the package still works offline. See ``rltetris/datasets.py``.
    """
    try:
        from rltetris.datasets import load_albano_shape_defs

        return load_albano_shape_defs()
    except Exception:
        return POLYGON_DEFS
