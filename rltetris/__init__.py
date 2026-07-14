"""RL-Tetris-Pro: parameterized 2D bin-packing environment and autonomous
reward-design research loop.

This package is the new, consolidated system described in PLAN.md. The original
scripts (`gym_env.py`, `model_ppo.py`, `model.py`) are left untouched for
reference; everything here supersedes them.
"""

from rltetris.reward import RewardConfig, LINEAR_BASELINE, CUBED_BASELINE, compute_reward
from rltetris.env import MovingPolygonsEnv, make_env

__all__ = [
    "RewardConfig",
    "LINEAR_BASELINE",
    "CUBED_BASELINE",
    "compute_reward",
    "MovingPolygonsEnv",
    "make_env",
]
