"""Compute/iteration budget guardrails (Milestone 3).

Enforces BOTH ceilings chosen for this project (halt on whichever is hit first):
  * wall-clock time for the whole session, AND
  * a variant count / total-timestep ceiling.

Plus two safety valves:
  * a per-variant timeout (so one hung training run can't eat the whole budget),
    exposed as a value the trainer's callback checks;
  * a kill-switch file -- if it exists, the loop stops cleanly after the current
    variant. This lets a human halt an unattended run without killing -9.

The accountant is checked *between* variants (can_start_variant) and the
per-variant timeout is checked *within* training (see train.TimeoutCallback).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

# Medium budget resolved in PLAN.md.
DEFAULT_MAX_WALLCLOCK_S = 6 * 3600      # ~6 hours
DEFAULT_MAX_VARIANTS = 20
DEFAULT_MAX_TOTAL_TIMESTEPS = 1_000_000
DEFAULT_PER_VARIANT_TIMEOUT_S = 20 * 60  # 20 min hard cap per variant
DEFAULT_KILL_SWITCH = "STOP"


@dataclass
class Budget:
    max_wallclock_s: float = DEFAULT_MAX_WALLCLOCK_S
    max_variants: int = DEFAULT_MAX_VARIANTS
    max_total_timesteps: int = DEFAULT_MAX_TOTAL_TIMESTEPS
    per_variant_timeout_s: float = DEFAULT_PER_VARIANT_TIMEOUT_S
    kill_switch_path: str = DEFAULT_KILL_SWITCH

    # runtime counters
    _start: float = field(default=0.0, init=False)
    variants_used: int = field(default=0, init=False)
    timesteps_used: int = field(default=0, init=False)

    def start(self) -> None:
        self._start = time.time()

    @property
    def elapsed_s(self) -> float:
        return time.time() - self._start if self._start else 0.0

    def kill_switch_tripped(self) -> bool:
        return os.path.exists(self.kill_switch_path)

    def can_start_variant(self, next_timesteps: int) -> Tuple[bool, str]:
        """Whether another variant may be launched. Returns (ok, reason)."""
        if self.kill_switch_tripped():
            return False, f"kill-switch file '{self.kill_switch_path}' present"
        if self.elapsed_s >= self.max_wallclock_s:
            return False, (
                f"wall-clock ceiling reached: {self.elapsed_s:.0f}s >= {self.max_wallclock_s:.0f}s"
            )
        if self.variants_used >= self.max_variants:
            return False, f"variant ceiling reached: {self.variants_used} >= {self.max_variants}"
        if self.timesteps_used + next_timesteps > self.max_total_timesteps:
            return False, (
                f"timestep ceiling would be exceeded: "
                f"{self.timesteps_used} + {next_timesteps} > {self.max_total_timesteps}"
            )
        return True, "ok"

    def record_variant(self, timesteps: int) -> None:
        self.variants_used += 1
        self.timesteps_used += int(timesteps)

    def summary(self) -> dict:
        return {
            "elapsed_s": round(self.elapsed_s, 1),
            "wallclock_remaining_s": round(max(0.0, self.max_wallclock_s - self.elapsed_s), 1),
            "variants_used": self.variants_used,
            "variants_remaining": max(0, self.max_variants - self.variants_used),
            "timesteps_used": self.timesteps_used,
            "timesteps_remaining": max(0, self.max_total_timesteps - self.timesteps_used),
        }
