"""Honest evaluation harness (Milestone 2).

Defines a *frozen, pre-registered* evaluation protocol and the win-gate used to
compare a candidate reward variant against the incumbent. The protocol is fixed
once and never tuned per variant -- that is what prevents cherry-picking (the
legacy scripts reported only the single best episode; SPEC section 3).

Primary honest metric: ``packing_efficiency`` (union-area / bbox_area). In this
env it equals ``space_utilization`` because the layout is collision-free by
construction (see env), but it is still computed and reported so any collision
bug shows up as a nonzero ``overlap_gap``.

A candidate *wins* only if BOTH:
  * its validity_rate is >= the incumbent's, AND
  * its mean packing_efficiency exceeds ``incumbent_mean + sigma * pooled_std``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence

import numpy as np

from rltetris.env import MovingPolygonsEnv
from rltetris.reward import RewardConfig


# --- Frozen protocol -----------------------------------------------------

# These constants are the pre-registered protocol. Do not change them between
# variants within a session, or comparisons become invalid.
DEFAULT_EVAL_SEEDS = (1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007)
DEFAULT_EVAL_MAX_STEPS = 880


@dataclass(frozen=True)
class EvalProtocol:
    seeds: Sequence[int] = DEFAULT_EVAL_SEEDS
    max_steps: int = DEFAULT_EVAL_MAX_STEPS
    deterministic: bool = True

    @property
    def n(self) -> int:
        return len(self.seeds)


@dataclass
class EvalResult:
    """Aggregated metrics over the protocol's seeds. ``packing_efficiency`` is
    the primary metric used by the win-gate."""

    reward_config: Dict
    n_seeds: int
    # means
    packing_efficiency: float
    space_utilization: float
    bbox_area: float
    validity_rate: float
    placement_time: float
    # dispersion
    packing_efficiency_std: float
    space_utilization_std: float
    overlap_gap_max: float
    # raw per-seed packing efficiencies (for auditing / re-aggregation)
    per_seed_efficiency: List[float] = field(default_factory=list)
    # Legality-gated success metric (the corrected gate's primary metric): each
    # episode contributes its packing_efficiency only if the final layout is
    # valid (collision-free); an invalid episode contributes a fixed penalty
    # (default 0.0). This makes the single scalar the gate decides on aware of
    # legality, so learning that shows up only as fewer overlaps is detectable.
    legal_efficiency: float = 0.0
    legal_efficiency_std: float = 0.0
    per_seed_legal_efficiency: List[float] = field(default_factory=list)
    # Mean union area of the final layout (for the union-vs-bbox decomposition).
    union_area: float = 0.0
    # Policy-collapse signal (M5): mean initial (random-init) bbox area and the
    # mean fractional bbox reduction (initial - final)/initial the policy
    # achieved. Defaults keep older baselines.json files loadable.
    initial_bbox_area: float = 0.0
    compaction_ratio: float = 0.0

    def to_dict(self) -> Dict:
        return asdict(self)


def _run_episode(model, reward_config: RewardConfig, seed: int, protocol: EvalProtocol,
                 allow_overlap: bool = True) -> Dict:
    """Run one deterministic episode to termination; return final honest metrics
    plus wall-clock placement time."""
    env = MovingPolygonsEnv(reward_config=reward_config, max_steps=protocol.max_steps,
                            allow_overlap=allow_overlap)
    obs, _ = env.reset(seed=seed)
    # Bounding box of the initial random (collision-free) layout -- the baseline
    # the policy must compact against (M5 policy-collapse signal).
    initial_bbox_area = env.prev_bbox_area
    rng = np.random.default_rng(seed)  # only used by the random fallback policy
    t0 = time.time()
    info = env.honest_metrics()  # baseline in case max_steps == 0
    while True:
        if model is None:
            # Random policy over the MultiDiscrete action space (reproducible).
            action = rng.integers(low=0, high=env.action_space.nvec)
        else:
            action, _ = model.predict(obs, deterministic=protocol.deterministic)
        obs, reward, done, truncated, info = env.step(action)
        if done or truncated:
            break
    placement_time = time.time() - t0
    env.close()
    info = dict(info)
    info["placement_time"] = placement_time
    info["initial_bbox_area"] = initial_bbox_area
    final_bbox = info.get("bbox_area", initial_bbox_area)
    info["compaction_ratio"] = (
        (initial_bbox_area - final_bbox) / initial_bbox_area if initial_bbox_area > 0 else 0.0
    )
    return info


def evaluate(model, reward_config: RewardConfig, protocol: Optional[EvalProtocol] = None,
             allow_overlap: bool = True, invalid_penalty_value: float = 0.0) -> EvalResult:
    """Evaluate a policy (an SB3 model, or ``None`` for a random policy) under
    the frozen protocol. Returns mean/std over the protocol's seeds.

    ``allow_overlap`` selects the env regime (default: the enriched overlap env).
    Keep it consistent with how the policy was trained.

    ``invalid_penalty_value`` is the score an *invalid* (overlapping) episode
    contributes to ``legal_efficiency`` in place of its raw union/bbox score
    (default 0.0 -- no coverage credit for an illegal layout)."""
    protocol = protocol or EvalProtocol()
    effs, utils, bboxes, times, valids, gaps = [], [], [], [], [], []
    init_bboxes, compactions, unions, legal_effs = [], [], [], []
    for seed in protocol.seeds:
        m = _run_episode(model, reward_config, seed, protocol, allow_overlap=allow_overlap)
        effs.append(m["packing_efficiency"])
        utils.append(m["space_utilization"])
        bboxes.append(m["bbox_area"])
        times.append(m["placement_time"])
        valid = not m["is_invalid"]
        valids.append(1.0 if valid else 0.0)
        # Legality-gated efficiency: coverage counts only for legal layouts.
        legal_effs.append(m["packing_efficiency"] if valid else invalid_penalty_value)
        gaps.append(abs(m["overlap_gap"]))
        init_bboxes.append(m["initial_bbox_area"])
        compactions.append(m["compaction_ratio"])
        unions.append(m.get("union_area", 0.0))

    return EvalResult(
        reward_config=reward_config.to_dict(),
        n_seeds=protocol.n,
        packing_efficiency=float(np.mean(effs)),
        space_utilization=float(np.mean(utils)),
        bbox_area=float(np.mean(bboxes)),
        validity_rate=float(np.mean(valids)),
        placement_time=float(np.mean(times)),
        packing_efficiency_std=float(np.std(effs)),
        space_utilization_std=float(np.std(utils)),
        overlap_gap_max=float(np.max(gaps)),
        per_seed_efficiency=[float(e) for e in effs],
        legal_efficiency=float(np.mean(legal_effs)),
        legal_efficiency_std=float(np.std(legal_effs)),
        per_seed_legal_efficiency=[float(e) for e in legal_effs],
        union_area=float(np.mean(unions)),
        initial_bbox_area=float(np.mean(init_bboxes)),
        compaction_ratio=float(np.mean(compactions)),
    )


def aggregate_replicates(results: List["EvalResult"]) -> "EvalResult":
    """Pool per-*training-seed* evaluation results into one EvalResult whose
    ``per_seed_efficiency`` is the vector of per-training-seed MEAN efficiencies
    (M4a). This makes the training seed the unit of replication, so the win-gate
    separates the reward effect from training-seed noise rather than treating
    correlated eval seeds within one policy as independent samples."""
    if not results:
        raise ValueError("aggregate_replicates: no results")
    if len(results) == 1:
        return results[0]
    means = [r.packing_efficiency for r in results]
    util_means = [r.space_utilization for r in results]
    legal_means = [r.legal_efficiency for r in results]
    return EvalResult(
        reward_config=results[0].reward_config,
        n_seeds=len(results),
        packing_efficiency=float(np.mean(means)),
        space_utilization=float(np.mean(util_means)),
        bbox_area=float(np.mean([r.bbox_area for r in results])),
        validity_rate=float(np.mean([r.validity_rate for r in results])),
        placement_time=float(np.mean([r.placement_time for r in results])),
        packing_efficiency_std=float(np.std(means)),
        space_utilization_std=float(np.std(util_means)),
        overlap_gap_max=float(np.max([r.overlap_gap_max for r in results])),
        per_seed_efficiency=[float(m) for m in means],  # one entry per training seed
        legal_efficiency=float(np.mean(legal_means)),
        legal_efficiency_std=float(np.std(legal_means)),
        per_seed_legal_efficiency=[float(m) for m in legal_means],
        union_area=float(np.mean([r.union_area for r in results])),
        initial_bbox_area=float(np.mean([r.initial_bbox_area for r in results])),
        compaction_ratio=float(np.mean([r.compaction_ratio for r in results])),
    )


# --- Win-gate ------------------------------------------------------------

@dataclass
class Comparison:
    wins: bool
    rationale: str
    incumbent_efficiency: float
    candidate_efficiency: float
    threshold: float
    p_value: float = 1.0
    effect: float = 0.0


def _metric_values(result: "EvalResult", metric: str):
    """Return (mean, per_seed_vector, std) for the requested success metric.

    ``"packing_efficiency"`` (default) preserves the M4 win-gate behaviour;
    ``"legal_efficiency"`` is the corrected, legality-aware gate metric."""
    if metric == "legal_efficiency":
        return (result.legal_efficiency, result.per_seed_legal_efficiency,
                result.legal_efficiency_std)
    return (result.packing_efficiency, result.per_seed_efficiency,
            result.packing_efficiency_std)


def _one_sided_significance(inc_samples, cand_samples, inc_mean: float, cand_mean: float,
                            inc_std: float, cand_std: float, inc_n: int, cand_n: int,
                            alpha: float):
    """Return (p_one_sided, significant) for H1: candidate mean > incumbent mean.

    Prefers a Welch two-sample t-test on the per-seed vectors (correct for small
    n and unequal variance -- the fix for the old std-vs-SEM error). Falls back
    to a normal SEM z-test when per-seed vectors are unavailable (e.g. synthetic
    results). Handles the zero-variance edge case explicitly."""
    inc = np.asarray(inc_samples, dtype=float)
    cand = np.asarray(cand_samples, dtype=float)
    mean_diff = float(cand_mean - inc_mean)

    if inc.size >= 2 and cand.size >= 2:
        combined_var = inc.var(ddof=1) + cand.var(ddof=1)
        if combined_var <= 1e-12:  # both constant -> decide by the mean gap
            return (0.0 if mean_diff > 0 else 1.0), (mean_diff > 0)
        from scipy import stats
        t, p_two = stats.ttest_ind(cand, inc, equal_var=False)
        if not np.isfinite(p_two):
            return (0.0 if mean_diff > 0 else 1.0), (mean_diff > 0)
        p_one = (p_two / 2.0) if t > 0 else (1.0 - p_two / 2.0)
        return p_one, (t > 0 and p_one < alpha)

    # Normal-approximation fallback using the standard ERROR of the mean.
    sem_inc = inc_std / math.sqrt(max(inc_n, 1))
    sem_cand = cand_std / math.sqrt(max(cand_n, 1))
    se = math.sqrt(sem_inc ** 2 + sem_cand ** 2)
    if se <= 1e-12:
        return (0.0 if mean_diff > 0 else 1.0), (mean_diff > 0)
    z = mean_diff / se
    p_one = 0.5 * (1.0 - math.erf(z / math.sqrt(2.0)))  # P(Z > z)
    return p_one, (z > 0 and p_one < alpha)


def compare(incumbent: EvalResult, candidate: EvalResult,
            alpha: float = 0.05, min_effect: float = 0.5,
            metric: str = "packing_efficiency") -> Comparison:
    """Decide whether ``candidate`` genuinely beats ``incumbent`` on ``metric``.

    A candidate wins iff ALL hold:
      * validity does not regress;
      * the candidate mean of ``metric`` exceeds the incumbent's by a one-sided
        Welch t-test at ``alpha`` (proper small-sample inference on the per-seed
        vectors -- replaces the old std-band that ignored the 1/sqrt(n) factor
        and was ~sqrt(n) too strict); AND
      * the improvement clears a minimum practical effect size ``min_effect``
        (absolute percentage points) so we don't chase statistically-significant
        but trivial gains.

    ``metric`` selects the success signal: ``"packing_efficiency"`` (default,
    the original legality-blind gate) or ``"legal_efficiency"`` (the corrected
    legality-aware gate, in which fewer overlaps raise the score).
    """
    inc_mean, inc_samples, inc_std = _metric_values(incumbent, metric)
    cand_mean, cand_samples, cand_std = _metric_values(candidate, metric)
    mean_diff = cand_mean - inc_mean
    threshold = inc_mean + min_effect  # practical bar (for reporting)

    if candidate.validity_rate < incumbent.validity_rate - 1e-9:
        return Comparison(
            wins=False,
            rationale=(
                f"validity regressed: {candidate.validity_rate:.2f} < "
                f"incumbent {incumbent.validity_rate:.2f}"
            ),
            incumbent_efficiency=inc_mean,
            candidate_efficiency=cand_mean,
            threshold=threshold,
            p_value=1.0,
            effect=mean_diff,
        )

    p_one, significant = _one_sided_significance(
        inc_samples, cand_samples, inc_mean, cand_mean, inc_std, cand_std,
        incumbent.n_seeds, candidate.n_seeds, alpha,
    )
    effect_ok = mean_diff >= min_effect
    wins = bool(significant and effect_ok)
    rationale = (
        f"Δeff={mean_diff:+.3f} (need ≥{min_effect}; effect_ok={effect_ok}); "
        f"Welch one-sided p={p_one:.4f} (α={alpha}; significant={significant}) "
        f"→ {'ACCEPT' if wins else 'reject'}; "
        f"validity {candidate.validity_rate:.2f} vs {incumbent.validity_rate:.2f}"
    )
    return Comparison(
        wins=wins,
        rationale=rationale,
        incumbent_efficiency=inc_mean,
        candidate_efficiency=cand_mean,
        p_value=p_one,
        effect=mean_diff,
        threshold=threshold,
    )
