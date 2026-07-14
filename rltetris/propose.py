"""Reward-variant proposer for the autonomous experiment loop (PLAN.md M4).

PLAN.md Milestone 4 step 1: "start from the incumbent-best config; apply a
*bounded mutation* (initially one weight/exponent at a time)" and record a
natural-language hypothesis. This module is that proposal step, kept pure and
deterministic so the loop's audit trail is reproducible.

Bounded-mutation strategy
-------------------------
Each :meth:`Proposer.propose` call mutates **exactly one** ``RewardConfig``
field (one axis), using a bounded, axis-appropriate step from the parent's
current value:

- ``util_exponent``: multiplicative step in [0.5x, 2x], clamped to [0.5, 6.0].
  The cubed incumbent (exponent 3) is the baseline to beat, so this axis gets
  the highest default priority.
- ``util_weight``: multiplicative step, clamped to [0.1, 10.0].
- ``bbox_shrink_weight``: values in [0.0, 1.0]. Bbox areas are ~10^5 scaled
  units, so the useful weights are tiny; when turning the term on from 0 we
  sample log-uniformly in [0.001, 0.1], otherwise a multiplicative step.
- ``dist_weight``: only **non-positive** values in [-0.01, 0.0]. A positive
  dist_weight would *reward* total pairwise distance, i.e. pay the agent to
  spread pieces apart -- the exact opposite of compact packing -- so the
  proposer never emits one. Negative values penalize spread (the commented-out
  ``ratio - max_dist`` shaping from SPEC section 2.2).
- ``terminal_bonus``: [0, 1e6] with log-ish steps (the cubed reward already
  reaches 1e6 at a perfect pack, so bonuses beyond that would dominate).

Why the overlap axes are deprioritized
--------------------------------------
The environment reverts any colliding move, so layouts are collision-free by
construction: ``overlap_pairs``/``overlap_area`` are always 0 and
``is_invalid`` is always False (the frozen M2 baselines confirm
``overlap_gap == 0.0`` and ``validity_rate == 1.0`` everywhere). Mutating
``overlap_penalty_weight`` or ``invalid_penalty`` therefore produces a reward
identical in behaviour to the parent -- a wasted training run. Both axes stay
in :data:`MUTABLE_AXES` for completeness (and in case the env's collision
handling ever changes), but with **zero default priority** they are only ever
sampled as a last resort when every effective axis has been banned by the M5
degeneracy hook.

Anti-repetition: the proposer remembers every ``(axis, value)`` pair it has
emitted this session and resamples on a repeat; after ~20 such collisions on
an axis it allows repeats rather than looping forever.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, Set, Tuple

from rltetris.reward import RewardConfig

# ---------------------------------------------------------------------------
# Axes and their default sampling priorities.
# ---------------------------------------------------------------------------

#: Relative probability of picking each axis. Overlap-related axes are 0.0
#: because the env reverts colliding moves, making those terms inert (see
#: module docstring); they are only used as a uniform fallback if *every*
#: positive-priority axis is banned.
AXIS_PRIORITY: Dict[str, float] = {
    "util_exponent": 3.0,
    "util_weight": 2.0,
    "bbox_shrink_weight": 2.0,
    "dist_weight": 1.5,
    "terminal_bonus": 1.0,
    "overlap_penalty_weight": 0.0,  # inert: env reverts collisions
    "invalid_penalty": 0.0,         # inert: env reverts collisions
}

#: All axes the proposer knows how to mutate (``overlap_mode`` is excluded:
#: with overlap always zero, switching "pairs"/"area" is a pure no-op).
MUTABLE_AXES: Tuple[str, ...] = tuple(AXIS_PRIORITY)

# Documented bounds per axis (inclusive), used by the samplers below and
# checkable from tests.
BOUNDS: Dict[str, Tuple[float, float]] = {
    "util_exponent": (0.5, 6.0),
    "util_weight": (0.1, 10.0),
    "bbox_shrink_weight": (0.0, 1.0),
    "dist_weight": (-0.01, 0.0),
    "terminal_bonus": (0.0, 1e6),
    "overlap_penalty_weight": (0.0, 1e3),
    "invalid_penalty": (0.0, 1e4),
}

_MAX_ATTEMPTS = 1000          # sampling attempts per propose() call
_MAX_AXIS_COLLISIONS = 20     # after this many repeats on an axis, allow them


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _round_sig(x: float, sig: int = 4) -> float:
    """Round to ``sig`` significant figures so proposed values are readable
    and hashable without float noise (bounds are inclusive, so rounding onto
    a bound is fine)."""
    if x == 0:
        return 0.0
    return round(x, -int(math.floor(math.log10(abs(x)))) + (sig - 1))


# ---------------------------------------------------------------------------
# Per-axis bounded samplers: (rng, old_value) -> new_value (pre-rounding).
# ---------------------------------------------------------------------------

def _sample_util_exponent(rng: random.Random, old: float) -> float:
    return _clamp(old * rng.uniform(0.5, 2.0), *BOUNDS["util_exponent"])


def _sample_util_weight(rng: random.Random, old: float) -> float:
    return _clamp(old * rng.uniform(0.5, 2.0), *BOUNDS["util_weight"])


def _sample_bbox_shrink_weight(rng: random.Random, old: float) -> float:
    if old <= 0.0:
        # Turning the term on: log-uniform in [1e-3, 1e-1] (bbox areas are
        # ~1e5 scaled units, so anything larger would swamp the util term).
        return 10.0 ** rng.uniform(-3.0, -1.0)
    return _clamp(old * rng.uniform(0.5, 2.0), *BOUNDS["bbox_shrink_weight"])


def _sample_dist_weight(rng: random.Random, old: float) -> float:
    # Non-positive only: negative = penalize spread = reward compactness.
    # Positive would reward spreading pieces apart (anti-goal), never emitted.
    old_mag = -old
    if old_mag <= 0.0:
        mag = 10.0 ** rng.uniform(-5.0, -2.0)  # log-uniform magnitude
    else:
        mag = _clamp(old_mag * rng.uniform(0.5, 2.0), 1e-6, 0.01)
    return -mag


def _sample_terminal_bonus(rng: random.Random, old: float) -> float:
    if old <= 0.0:
        return 10.0 ** rng.uniform(2.0, 6.0)  # log-uniform in [1e2, 1e6]
    return _clamp(old * 10.0 ** rng.uniform(-1.0, 1.0), 1.0, 1e6)


def _sample_overlap_penalty_weight(rng: random.Random, old: float) -> float:
    # Only reachable via the all-effective-axes-banned fallback (inert term).
    if old <= 0.0:
        return 10.0 ** rng.uniform(-1.0, 2.0)
    return _clamp(old * rng.uniform(0.5, 2.0), *BOUNDS["overlap_penalty_weight"])


def _sample_invalid_penalty(rng: random.Random, old: float) -> float:
    # Only reachable via the all-effective-axes-banned fallback (inert term).
    if old <= 0.0:
        return 10.0 ** rng.uniform(0.0, 3.0)
    return _clamp(old * rng.uniform(0.5, 2.0), *BOUNDS["invalid_penalty"])


_SAMPLERS: Dict[str, Callable[[random.Random, float], float]] = {
    "util_exponent": _sample_util_exponent,
    "util_weight": _sample_util_weight,
    "bbox_shrink_weight": _sample_bbox_shrink_weight,
    "dist_weight": _sample_dist_weight,
    "terminal_bonus": _sample_terminal_bonus,
    "overlap_penalty_weight": _sample_overlap_penalty_weight,
    "invalid_penalty": _sample_invalid_penalty,
}


# ---------------------------------------------------------------------------
# Hypothesis text.
# ---------------------------------------------------------------------------

def _hypothesis(axis: str, old: float, new: float) -> str:
    direction = "Raising" if new > old else "Lowering"
    if axis == "util_exponent":
        effect = (
            "should sharpen the reward gradient near dense packs and push toward tighter layouts"
            if new > old
            else "should flatten the utilization curve and ease early exploration"
        )
        return f"{direction} util_exponent from {old:g} to {new:g} {effect}."
    if axis == "util_weight":
        return (
            f"{direction} util_weight from {old:g} to {new:g} should rescale the utilization "
            f"term against the shaping terms and shift how aggressively packing density is chased."
        )
    if axis == "bbox_shrink_weight":
        return (
            f"Changing bbox_shrink_weight from {old:g} to {new:g} should reward per-step "
            f"bounding-box shrinkage, giving a denser learning signal between terminal states."
        )
    if axis == "dist_weight":
        return (
            f"Changing dist_weight from {old:g} to {new:g} should penalize pairwise spread "
            f"and steer the policy toward compact clustering, lifting packing efficiency."
        )
    if axis == "terminal_bonus":
        return (
            f"Changing terminal_bonus from {old:g} to {new:g} should strengthen the "
            f"end-of-episode incentive to finish on a tight, complete pack."
        )
    # Overlap axes: honest hypothesis -- inert in the current env.
    return (
        f"Changing {axis} from {old:g} to {new:g} should have no behavioural effect in the "
        f"current env (collisions are reverted, so overlap never occurs); exploratory only."
    )


# ---------------------------------------------------------------------------
# Proposal + Proposer.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Proposal:
    """One bounded single-axis mutation of a parent config, with the
    natural-language hypothesis PLAN.md M4 requires the audit log to carry."""

    config: RewardConfig
    hypothesis: str
    axis: str
    parent_summary: dict = field(default_factory=dict)


class Proposer:
    """Deterministic bounded-mutation proposer (PLAN.md M4 step 1).

    Owns a private :class:`random.Random` seeded at construction -- no global
    RNG state is touched -- so two proposers with the same seed emit identical
    proposal sequences from identical parents.
    """

    def __init__(self, rng_seed: int = 0) -> None:
        self._rng = random.Random(rng_seed)
        self._seen: Set[Tuple[str, float]] = set()
        self._collisions: Dict[str, int] = {axis: 0 for axis in MUTABLE_AXES}

    def propose(
        self,
        parent: RewardConfig,
        banned_axes: FrozenSet[str] | Set[str] = frozenset(),
    ) -> Proposal:
        """Return a :class:`Proposal` mutating exactly one non-banned axis.

        ``banned_axes`` are axes the loop has flagged as degenerate
        neighborhoods (M5 hook: "if a whole neighborhood is degenerate, fall
        back to the incumbent and mutate a different axis"). Raises
        ``ValueError`` if every mutable axis is banned.
        """
        candidates = [a for a in MUTABLE_AXES if a not in banned_axes]
        if not candidates:
            raise ValueError(
                "All mutation axes are banned "
                f"(banned_axes={sorted(banned_axes)}); the loop has no "
                "remaining reward-config neighborhood to explore -- converge instead."
            )
        weights = [AXIS_PRIORITY[a] for a in candidates]
        if sum(weights) <= 0:
            # Only the inert overlap axes remain un-banned: fall back to a
            # uniform draw rather than refusing outright.
            weights = [1.0] * len(candidates)

        for _ in range(_MAX_ATTEMPTS):
            axis = self._rng.choices(candidates, weights=weights, k=1)[0]
            old = getattr(parent, axis)
            new = _round_sig(_SAMPLERS[axis](self._rng, old))
            if new == old:
                continue  # clamping/rounding produced a no-op; resample
            key = (axis, new)
            if key in self._seen and self._collisions[axis] < _MAX_AXIS_COLLISIONS:
                self._collisions[axis] += 1
                continue  # already proposed this exact (axis, value); resample
            config = parent.mutate(**{axis: new})  # validates the result
            if config == parent:
                continue  # paranoia: never return the parent unchanged
            self._seen.add(key)
            return Proposal(
                config=config,
                hypothesis=_hypothesis(axis, old, new),
                axis=axis,
                parent_summary=parent.to_dict(),
            )
        raise RuntimeError(
            f"Proposer failed to find a novel bounded mutation of {parent!r} "
            f"within {_MAX_ATTEMPTS} attempts (candidates={candidates})."
        )
