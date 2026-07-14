"""Parameterized reward function for the packing environment.

The reward used to be a single hardcoded expression inside ``step()`` -- linear
``ratio`` in ``gym_env.py`` and ``ratio ** 3`` in ``model_ppo.py`` (SPEC
section 2). Here the reward is a *data object* (:class:`RewardConfig`) so that
variants can be generated programmatically by the autonomous loop instead of by
editing source.

Design: reward is a weighted sum of named terms computed from a
:class:`RewardContext` snapshot of the environment at a step. Penalties carry a
non-negative weight and are subtracted internally, so raising a penalty weight
always makes that behaviour less attractive.

    reward = util_weight * (space_utilization ** util_exponent)
             + dist_weight * total_pairwise_distance
             + bbox_shrink_weight * (prev_bbox_area - bbox_area)
             - overlap_penalty_weight * overlap_term
             - invalid_penalty * is_invalid
             + (terminal_bonus if done else 0)

The two legacy rewards are exactly two configs (see :data:`LINEAR_BASELINE` and
:data:`CUBED_BASELINE`), which is what lets the loop compare new variants
honestly against the manually-tuned starting point.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Dict


@dataclass(frozen=True)
class RewardConfig:
    """All tunable coefficients of the reward. Frozen so a config is a stable,
    hashable identity for a variant.

    ``space_utilization`` is expressed as a percentage in ``[0, 100]`` (matching
    the legacy ``ratio``), so ``util_exponent`` operates on that scale -- e.g.
    the cubed baseline reaches ``100 ** 3`` at a perfect pack, exactly as before.
    """

    # Utilization term (the gameable sum-of-areas ratio; see SPEC section 2.1).
    util_weight: float = 1.0
    util_exponent: float = 1.0

    # Overlap penalty. ``overlap_mode`` selects how overlap is measured:
    #   "pairs" -> number of overlapping polygon pairs
    #   "area"  -> total pairwise intersection area (scaled units)
    overlap_penalty_weight: float = 0.0
    overlap_mode: str = "pairs"

    # Spread penalty/bonus: sum of pairwise distances between polygons. A
    # negative weight reproduces the commented-out ``ratio - max_dist`` shaping.
    dist_weight: float = 0.0

    # Bonus for shrinking the global bounding box relative to the previous step.
    bbox_shrink_weight: float = 0.0

    # One-off bonus when the episode terminates on a perfect pack.
    terminal_bonus: float = 0.0

    # Penalty applied whenever the current layout contains any collision.
    invalid_penalty: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def mutate(self, **changes: Any) -> "RewardConfig":
        """Return a copy with selected fields overridden (used by the loop's
        proposal step). Validates the result."""
        new = replace(self, **changes)
        new.validate()
        return new

    def validate(self) -> None:
        if self.overlap_mode not in ("pairs", "area"):
            raise ValueError(f"overlap_mode must be 'pairs' or 'area', got {self.overlap_mode!r}")
        if self.overlap_penalty_weight < 0:
            raise ValueError("overlap_penalty_weight must be >= 0 (it is subtracted internally)")
        if self.invalid_penalty < 0:
            raise ValueError("invalid_penalty must be >= 0 (it is subtracted internally)")


@dataclass
class RewardContext:
    """Snapshot of the environment quantities a reward term may depend on.

    Kept separate from the environment so :func:`compute_reward` is pure and
    unit-testable in isolation.
    """

    space_utilization: float          # sum(piece areas) / bbox_area * 100
    overlap_pairs: int                 # count of overlapping polygon pairs
    overlap_area: float                # total pairwise intersection area
    total_pairwise_distance: float     # sum of pairwise polygon distances
    bbox_area: float                   # current global bounding-box area
    prev_bbox_area: float              # bounding-box area before this step
    is_invalid: bool                   # any collision present in current layout
    done: bool                         # episode terminated on a perfect pack


def compute_reward(cfg: RewardConfig, ctx: RewardContext) -> float:
    """Evaluate the parameterized reward for one step. Pure function of
    ``(cfg, ctx)``."""
    util_term = cfg.util_weight * (ctx.space_utilization ** cfg.util_exponent)

    if cfg.overlap_mode == "pairs":
        overlap_term = ctx.overlap_pairs
    else:  # "area"
        overlap_term = ctx.overlap_area

    reward = (
        util_term
        + cfg.dist_weight * ctx.total_pairwise_distance
        + cfg.bbox_shrink_weight * (ctx.prev_bbox_area - ctx.bbox_area)
        - cfg.overlap_penalty_weight * overlap_term
        - cfg.invalid_penalty * (1.0 if ctx.is_invalid else 0.0)
    )
    if ctx.done:
        reward += cfg.terminal_bonus
    return float(reward)


# --- The two manually-tuned rewards, expressed as configs (SPEC section 2) ---

# gym_env.py: reward = ratio  (linear utilization, no other terms).
LINEAR_BASELINE = RewardConfig(util_weight=1.0, util_exponent=1.0)

# model_ppo.py: reward = ratio ** 3  (cubed utilization, no other terms).
CUBED_BASELINE = RewardConfig(util_weight=1.0, util_exponent=3.0)
