"""Canonical parameterized 2D packing environment (Milestone 1).

Consolidates the two divergent forks (`gym_env.py`, `model_ppo.py`) into one
`gymnasium.Env` whose reward is fully determined by a :class:`RewardConfig`.
Fixes carried over from SPEC section 4:

* real episode horizon (``max_steps``) instead of a one-step "episode";
* working ``reset(seed=...)`` for reproducible rollouts;
* headless construction (no unconditional display window; SDL dummy driver);
* device is chosen by the caller, not hardcoded to CUDA;
* movement/collision logic lives on the env, so ``Polygon.move`` no longer
  constructs a throwaway ``MovingPolygonsEnv`` on every step.

Observation and action design (PLAN_v2 R1/R2, after the learnability diagnosis):
the earlier 64x64 image observation was near-static (sub-pixel per-step change)
and did not encode which piece was selected, so PPO collapsed to a constant
action. This env uses a **geometric vector observation** (per-piece pose +
selected flag + global bbox/step features) with an ``MlpPolicy``, and a
**MultiDiscrete action** that gives the agent selection agency over which piece
to move plus coarse/fine move primitives whose effects are perceptible.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

import gymnasium as gym
from gymnasium import spaces
import shapely.geometry
from shapely.ops import unary_union

from rltetris.reward import RewardConfig, RewardContext, compute_reward, LINEAR_BASELINE
from rltetris.shapes import default_shape_defs, POINT_SCALE

# World geometry (matches the legacy constants: WIDTH*0.2, scaled points *0.05).
WORLD_WIDTH = 4000
WORLD_HEIGHT = 4000
CANVAS_W = WORLD_WIDTH * 0.2   # 800.0 -- placement bounds
CANVAS_H = WORLD_HEIGHT * 0.2

# --- Action design (PLAN_v2 R2) ------------------------------------------
# Action = MultiDiscrete([n_pieces, N_MOVE_PRIMITIVES]): the agent selects WHICH
# piece to act on (selection agency, replacing round-robin) and a coarse/fine
# move primitive (perceptible effects). Move primitives (2nd dimension):
M_NOOP = 0
M_LEFT_C, M_RIGHT_C, M_UP_C, M_DOWN_C = 1, 2, 3, 4     # coarse translations
M_LEFT_F, M_RIGHT_F, M_UP_F, M_DOWN_F = 5, 6, 7, 8     # fine translations
M_ROT_CW, M_ROT_CCW = 9, 10
N_MOVE_PRIMITIVES = 11

# Per-piece observation features + global features (PLAN_v2 R1).
PER_PIECE_FEATURES = 7   # x, y, w, h, sin(theta), cos(theta), selected_flag
GLOBAL_FEATURES = 3      # bbox_w, bbox_h, step_frac


class Polygon:
    """Lightweight geometry holder. All transforms are driven by the env; this
    class only stores state and applies a requested translation/rotation."""

    def __init__(self, points: List[Tuple[int, int]], color: Tuple[int, int, int]):
        self.points = points
        self.scaled_points = [(x * POINT_SCALE, y * POINT_SCALE) for x, y in points]
        self.color = color
        self.width = max(x for x, y in points)
        self.height = max(y for x, y in points)
        self.scaled_width = self.width * POINT_SCALE
        self.scaled_height = self.height * POINT_SCALE
        self.x = 0.0
        self.y = 0.0
        self.rotation = 0.0  # cumulative rotation in degrees (for the observation)

    def placed_points(self) -> List[Tuple[float, float]]:
        return [(px + self.x, py + self.y) for px, py in self.scaled_points]

    def geometry(self) -> shapely.geometry.Polygon:
        return shapely.geometry.Polygon(self.placed_points())


def _rotate(points, angle_deg: float):
    """Rotate points (degrees) about their centroid."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    cx, cy = sum(xs) / len(xs), sum(ys) / len(ys)
    a = math.radians(angle_deg)
    ca, sa = math.cos(a), math.sin(a)
    out = []
    for x, y in points:
        dx, dy = x - cx, y - cy
        out.append((cx + dx * ca - dy * sa, cy + dx * sa + dy * ca))
    return out


def _shoelace_area(points) -> float:
    n = len(points)
    area = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


class MovingPolygonsEnv(gym.Env):
    """One selected polygon is transformed per step (round-robin). Reward is
    computed from :class:`RewardConfig`."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        reward_config: Optional[RewardConfig] = None,
        max_steps: int = 880,
        coarse_step: float = 40.0,
        fine_step: float = 5.0,
        rotate_step: float = 15.0,
        shape_defs=None,
        allow_overlap: bool = True,
    ):
        super().__init__()
        self.reward_config = reward_config if reward_config is not None else LINEAR_BASELINE
        self.max_steps = int(max_steps)
        # Coarse ~5% of the canvas (perceptible for credit assignment); fine for
        # tight final packing; rotation large enough to matter (PLAN_v2 R2).
        self.coarse_step = float(coarse_step)
        self.fine_step = float(fine_step)
        self.rotate_step = float(rotate_step)
        # Enriched env (PLAN_v2, decision 1): when True, colliding moves are NOT
        # reverted -- pieces may overlap, so the overlap/invalid reward axes are
        # live and `packing_efficiency` (union/bbox) diverges from
        # `space_utilization` (sum/bbox). When False, the env reverts colliding
        # moves and stays collision-free (the original M1 behaviour).
        self.allow_overlap = bool(allow_overlap)
        # Working problem instance: real albano pieces by default (falls back to
        # the hand-transcribed shapes if the dataset file is absent).
        self.shape_defs = shape_defs if shape_defs is not None else default_shape_defs()
        self.n_pieces = len(self.shape_defs)

        # R1: geometric vector observation. R2: MultiDiscrete (piece, primitive).
        obs_dim = self.n_pieces * PER_PIECE_FEATURES + GLOBAL_FEATURES
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete([self.n_pieces, N_MOVE_PRIMITIVES])

        self.polygons: List[Polygon] = []
        self.last_piece = -1       # piece acted on last step (for selected_flag)
        self.step_count = 0
        self.prev_bbox_area = 0.0

    # --- lifecycle -------------------------------------------------------

    def reset(self, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)  # sets self.np_random deterministically
        self.polygons = [Polygon(pts, color) for pts, color in self.shape_defs]
        self._initialize_random_positions()
        self.last_piece = -1
        self.step_count = 0
        self.prev_bbox_area = self._bbox_area()
        return self._observation(), {}

    def step(self, action):
        # prev_bbox_area holds the bounding box from before this action (set at
        # the end of the previous step / at reset), so no extra bbox pass here.
        prev_bbox = self.prev_bbox_area
        # R2: the agent selects which piece to act on plus a move primitive.
        piece_idx, primitive = int(action[0]), int(action[1])
        piece_idx = max(0, min(piece_idx, self.n_pieces - 1))
        self._apply_action(self.polygons[piece_idx], primitive)
        self.last_piece = piece_idx
        self.step_count += 1

        bbox_area, space_utilization = self._cheap_metrics()
        cfg = self.reward_config

        # Expensive O(n^2) shapely quantities are only computed when a reward
        # term actually needs them. In the enriched overlap mode these can be
        # nonzero; in collision-free mode (allow_overlap=False) they stay 0.
        overlap_pairs = 0
        overlap_area = 0.0
        is_invalid = False
        if cfg.overlap_penalty_weight != 0.0 or cfg.invalid_penalty != 0.0:
            overlap_pairs, overlap_area = self._overlap(compute_area=(cfg.overlap_mode == "area"))
            is_invalid = overlap_pairs > 0

        total_pairwise_distance = self._pairwise_distance() if cfg.dist_weight != 0.0 else 0.0

        # A perfect pack is the only terminal condition; validity is confirmed
        # lazily (only if utilization actually reaches 100).
        perfect = space_utilization >= 100.0
        if perfect and overlap_pairs == 0 and cfg.overlap_penalty_weight == 0.0 and cfg.invalid_penalty == 0.0:
            is_invalid = self._overlap(compute_area=False)[0] > 0
        done = perfect and not is_invalid
        truncated = self.step_count >= self.max_steps

        ctx = RewardContext(
            space_utilization=space_utilization,
            overlap_pairs=overlap_pairs,
            overlap_area=overlap_area,
            total_pairwise_distance=total_pairwise_distance,
            bbox_area=bbox_area,
            prev_bbox_area=prev_bbox,
            is_invalid=is_invalid,
            done=done,
        )
        reward = compute_reward(cfg, ctx)

        self.prev_bbox_area = bbox_area

        info = {"space_utilization": space_utilization, "bbox_area": bbox_area}
        # The full honest metric set (incl. union-based packing efficiency) is
        # only computed at episode end -- that's the layout the evaluator scores.
        if done or truncated:
            info.update(self.honest_metrics())
        return self._observation(), reward, done, truncated, info

    def close(self):
        pass

    # --- actions & collisions -------------------------------------------

    # Coarse/fine translation primitives -> (dx sign, dy sign, step attr).
    _TRANSLATIONS = {
        M_LEFT_C: (-1.0, 0.0, "coarse_step"), M_RIGHT_C: (1.0, 0.0, "coarse_step"),
        M_UP_C: (0.0, -1.0, "coarse_step"), M_DOWN_C: (0.0, 1.0, "coarse_step"),
        M_LEFT_F: (-1.0, 0.0, "fine_step"), M_RIGHT_F: (1.0, 0.0, "fine_step"),
        M_UP_F: (0.0, -1.0, "fine_step"), M_DOWN_F: (0.0, 1.0, "fine_step"),
    }

    def _apply_action(self, poly: Polygon, primitive: int) -> None:
        """Apply a move primitive. In collision-free mode (``allow_overlap=False``)
        a move that introduces a collision is reverted; in the enriched overlap
        mode the move stands and the overlap is left for the reward to price."""
        if primitive == M_NOOP:
            return

        if primitive in self._TRANSLATIONS:
            sx, sy, step_attr = self._TRANSLATIONS[primitive]
            step = getattr(self, step_attr)
            new_x = min(max(poly.x + sx * step, 0.0), CANVAS_W - poly.scaled_width)
            new_y = min(max(poly.y + sy * step, 0.0), CANVAS_H - poly.scaled_height)
            old_x, old_y = poly.x, poly.y
            poly.x, poly.y = new_x, new_y
            if not self.allow_overlap and self._collides(poly):
                poly.x, poly.y = old_x, old_y
        elif primitive in (M_ROT_CW, M_ROT_CCW):
            angle = self.rotate_step if primitive == M_ROT_CW else -self.rotate_step
            old_points, old_rot = poly.scaled_points, poly.rotation
            poly.scaled_points = _rotate(poly.scaled_points, angle)
            poly.rotation = (poly.rotation + angle) % 360.0
            if not self.allow_overlap and self._collides(poly):
                poly.scaled_points, poly.rotation = old_points, old_rot

    def _collides(self, poly: Polygon) -> bool:
        """True if ``poly`` intersects any other polygon in the current layout."""
        geom = poly.geometry()
        for other in self.polygons:
            if other is poly:
                continue
            if geom.intersects(other.geometry()):
                return True
        return False

    def _initialize_random_positions(self) -> None:
        for poly in self.polygons:
            for _ in range(200):  # bounded rejection sampling
                poly.x = float(self.np_random.integers(0, max(1, int(CANVAS_W - poly.scaled_width))))
                poly.y = float(self.np_random.integers(0, max(1, int(CANVAS_H - poly.scaled_height))))
                if not self._collides(poly):
                    break

    # --- metrics ---------------------------------------------------------

    def _bbox_extents(self):
        min_x = min(p.x for p in self.polygons)
        max_x = max(p.x + p.scaled_width for p in self.polygons)
        min_y = min(p.y for p in self.polygons)
        max_y = max(p.y + p.scaled_height for p in self.polygons)
        return min_x, min_y, max_x, max_y

    def _bbox_area(self) -> float:
        min_x, min_y, max_x, max_y = self._bbox_extents()
        return (max_x - min_x) * (max_y - min_y)

    def _cheap_metrics(self):
        """Bounding-box area and space-utilization %. No shapely -- cheap enough
        to compute every step."""
        bbox_area = self._bbox_area()
        total_piece_area = sum(_shoelace_area(p.scaled_points) for p in self.polygons)
        space_utilization = (total_piece_area / bbox_area) * 100.0 if bbox_area > 0 else 0.0
        return bbox_area, space_utilization

    def _overlap(self, compute_area: bool):
        """Return (overlap_pairs, overlap_area) via pairwise shapely tests."""
        geoms = [p.geometry() for p in self.polygons]
        pairs = 0
        area = 0.0
        for i in range(len(geoms)):
            for j in range(i + 1, len(geoms)):
                if geoms[i].intersects(geoms[j]):
                    inter = geoms[i].intersection(geoms[j]).area
                    if inter > 0:
                        pairs += 1
                        if compute_area:
                            area += inter
        return pairs, area

    def _pairwise_distance(self) -> float:
        geoms = [p.geometry() for p in self.polygons]
        total = 0.0
        for i in range(len(geoms)):
            for j in range(i + 1, len(geoms)):
                total += geoms[i].distance(geoms[j])
        return total

    def honest_metrics(self) -> dict:
        """The full evaluation metric set for the *current* layout, including the
        union-based packing efficiency (the primary honest metric, M2). Computed
        on demand -- typically once per episode at termination."""
        geoms = [p.geometry() for p in self.polygons]
        bbox_area, space_utilization = self._cheap_metrics()
        union_area = unary_union(geoms).area
        packing_efficiency = (union_area / bbox_area) * 100.0 if bbox_area > 0 else 0.0
        overlap_pairs, _ = self._overlap(compute_area=False)
        return {
            "space_utilization": space_utilization,
            "packing_efficiency": packing_efficiency,
            # In overlap mode this grows as the policy games utilization by
            # stacking pieces; in collision-free mode it stays ~0.
            "overlap_gap": space_utilization - packing_efficiency,
            "overlap_pairs": overlap_pairs,
            "is_invalid": overlap_pairs > 0,
            "bbox_area": bbox_area,
            # Raw union/bbox components, reported so union-vs-bbox can be
            # decomposed after the fact (does the policy shrink bbox, or spread
            # pieces so union grows with it?). packing_efficiency == union/bbox.
            "union_area": union_area,
        }

    # --- observation -----------------------------------------------------

    def _observation(self) -> np.ndarray:
        """Geometric vector observation (PLAN_v2 R1): per-piece pose + selected
        flag, then global bounding-box and progress features. Exact geometry, so
        the policy can perceive both what it controls and the effect of acting."""
        min_x, min_y, max_x, max_y = self._bbox_extents()
        feats = []
        for i, p in enumerate(self.polygons):
            theta = math.radians(p.rotation)
            feats.extend((
                p.x / CANVAS_W,
                p.y / CANVAS_H,
                p.scaled_width / CANVAS_W,
                p.scaled_height / CANVAS_H,
                math.sin(theta),
                math.cos(theta),
                1.0 if i == self.last_piece else 0.0,   # last piece acted on
            ))
        feats.extend((
            (max_x - min_x) / CANVAS_W,
            (max_y - min_y) / CANVAS_H,
            self.step_count / self.max_steps if self.max_steps else 0.0,
        ))
        return np.asarray(feats, dtype=np.float32)


def make_env(reward_config: Optional[RewardConfig] = None, max_steps: int = 880,
             monitor_path: Optional[str] = None, allow_overlap: bool = True):
    """Factory: an env (optionally Monitor-wrapped) for a given reward config."""
    env = MovingPolygonsEnv(reward_config=reward_config, max_steps=max_steps,
                            allow_overlap=allow_overlap)
    if monitor_path is not None:
        from stable_baselines3.common.monitor import Monitor
        env = Monitor(env, monitor_path)
    return env
