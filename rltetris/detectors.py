"""Degeneracy / reward-gaming detectors (Milestone 5).

Pure functions over an :class:`EvalResult` (and the incumbent, and the training
outcome). Each returns a short *failure-signature* string when it fires, or
``None`` otherwise. :func:`run_detectors` collects everything that fired.

The loop's ``check_degenerate`` hook calls :func:`run_detectors`; any non-empty
result makes the decide step auto-reject the variant as ``"degenerate"`` and add
the mutated axis to the loop's ``banned_axes`` so the next proposal moves away
from that reward-config neighborhood (PLAN.md M5).

Mapping to the PLAN.md M5 signals, adapted to this env:

* **Reward hacking via overlap** -> :func:`detect_overlap_gap`. The env reverts
  colliding moves, so overlap can never occur and ``overlap_gap`` should be ~0.
  A nonzero gap therefore means either a collision-check bug or genuine gaming;
  either way the variant is not trustworthy. Kept as an integrity guard.
* **Validity collapse** -> :func:`detect_validity_collapse`.
* **Policy collapse** -> :func:`detect_policy_collapse`, via the bounding-box
  compaction ratio: did the policy actually shrink the layout below the random
  initialization, or did it freeze? This is the most relevant degeneracy for
  this env (overlap gaming is impossible here).
* **Reward up / efficiency flat-or-down** -> :func:`detect_efficiency_regression`:
  a reward change that makes packing markedly *worse* than the incumbent means
  the optimizer climbed a misaligned proxy; ban that axis.
* **Numeric blowup** -> :func:`detect_numeric_blowup`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional

from rltetris.evaluate import EvalResult


@dataclass
class DetectorConfig:
    min_validity: float = 0.999           # collision-free env -> expect 1.0
    max_overlap_gap: float = 1e-3         # expect ~0; larger => bug/gaming
    # Calibrated: a trained cubed policy compacts ~21% of the initial bbox while
    # a random/collapsed policy compacts ~0.6%. 1% sits safely in that gap, so
    # working policies clear it easily and only genuine collapse trips it.
    min_compaction: float = 0.01          # must shrink bbox >=1% vs random init
    regression_sigma: float = 3.0         # markedly-worse-than-incumbent margin


@dataclass
class DegenerateInputs:
    candidate: EvalResult
    incumbent: Optional[EvalResult] = None
    train_outcome: Any = None


def _finite(x) -> bool:
    return x is not None and not math.isnan(x) and not math.isinf(x)


def detect_numeric_blowup(inp: DegenerateInputs, cfg: DetectorConfig) -> Optional[str]:
    c = inp.candidate
    checks = {
        "packing_efficiency": c.packing_efficiency,
        "space_utilization": c.space_utilization,
        "validity_rate": c.validity_rate,
        "bbox_area": c.bbox_area,
    }
    bad = [k for k, v in checks.items() if not _finite(v)]
    if bad:
        return f"numeric_blowup: non-finite metrics {bad}"
    return None


def detect_validity_collapse(inp: DegenerateInputs, cfg: DetectorConfig) -> Optional[str]:
    c = inp.candidate
    if c.validity_rate < cfg.min_validity:
        return (
            f"validity_collapse: validity_rate {c.validity_rate:.3f} "
            f"< {cfg.min_validity} (final layouts contain collisions)"
        )
    return None


def detect_overlap_gap(inp: DegenerateInputs, cfg: DetectorConfig) -> Optional[str]:
    c = inp.candidate
    if c.overlap_gap_max > cfg.max_overlap_gap:
        return (
            f"overlap_gap: max gap {c.overlap_gap_max:.4f} > {cfg.max_overlap_gap} "
            f"(collision-free invariant violated -- collision-check bug or gaming)"
        )
    return None


def detect_policy_collapse(inp: DegenerateInputs, cfg: DetectorConfig) -> Optional[str]:
    c = inp.candidate
    # Only assessable when the evaluator recorded the initial bbox (real runs).
    # Stubbed/legacy EvalResults leave initial_bbox_area == 0 -> skip.
    if getattr(c, "initial_bbox_area", 0.0) <= 0:
        return None
    if c.compaction_ratio < cfg.min_compaction:
        return (
            f"policy_collapse: compaction_ratio {c.compaction_ratio:.3f} "
            f"< {cfg.min_compaction} (policy barely reduced the bounding box "
            f"vs random init -- it stopped packing)"
        )
    return None


def detect_efficiency_regression(inp: DegenerateInputs, cfg: DetectorConfig) -> Optional[str]:
    c = inp.candidate
    inc = inp.incumbent
    if inc is None:
        return None
    pooled = math.sqrt(c.packing_efficiency_std ** 2 + inc.packing_efficiency_std ** 2)
    threshold = inc.packing_efficiency - cfg.regression_sigma * pooled
    if c.packing_efficiency < threshold:
        return (
            f"efficiency_regression: {c.packing_efficiency:.3f} < incumbent "
            f"{inc.packing_efficiency:.3f} - {cfg.regression_sigma}*pooled {pooled:.3f} "
            f"(this reward region actively harms packing)"
        )
    return None


ALL_DETECTORS = (
    detect_numeric_blowup,
    detect_validity_collapse,
    detect_overlap_gap,
    detect_policy_collapse,
    detect_efficiency_regression,
)


def run_detectors(inp: DegenerateInputs, cfg: Optional[DetectorConfig] = None) -> List[str]:
    """Run every detector; return the list of failure signatures that fired
    (empty list == the variant looks healthy)."""
    cfg = cfg or DetectorConfig()
    signatures: List[str] = []
    for det in ALL_DETECTORS:
        sig = det(inp, cfg)
        if sig:
            signatures.append(sig)
    return signatures
