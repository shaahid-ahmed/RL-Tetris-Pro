"""Autonomous experiment loop orchestrator (Milestone 4).

The propose -> train -> evaluate -> decide -> log cycle from PLAN.md M4,
bounded by the M3 budget accountant and recorded one JSONL line per iteration
in the append-only registry, so the whole unattended session is reconstructable
afterward -- not a black box.

Session shape (registry records):
  * one ``session_start`` record (budget config + incumbent metrics),
  * one record per variant tried (config, hypothesis, metrics, decision,
    rationale, budget snapshot),
  * one ``session_end`` record with the stop reason.

Dependency injection for testability (no SB3 / W&B needed in tests):
  * ``train_fn`` defaults to :func:`rltetris.train.train_variant`,
  * ``eval_fn``  defaults to :func:`rltetris.evaluate.evaluate`,
  * ``proposer`` is any object with ``.propose(parent, banned_axes)`` returning
    an object with ``.config`` / ``.hypothesis`` / ``.axis``; it defaults to
    :class:`rltetris.propose.Proposer`, imported lazily inside :meth:`run` so
    this module stays importable before ``propose.py`` exists.
"""

from __future__ import annotations

import json
import os
import traceback
from typing import Any, Callable, Dict, List, Optional, Set

from rltetris.budget import Budget
from rltetris.registry import RunRegistry
from rltetris.reward import RewardConfig
from rltetris.evaluate import EvalProtocol, EvalResult, Comparison, compare
from rltetris.train import train_variant, TrainOutcome


class ExperimentLoop:
    """Runs the bounded autonomous reward-search session end-to-end."""

    def __init__(
        self,
        *,
        budget: Optional[Budget] = None,
        registry: Optional[RunRegistry] = None,
        proposer: Any = None,
        timesteps_per_variant: int = 50000,
        train_seed: int = 0,
        train_seeds: Optional[list] = None,
        runs_root: str = "runs",
        patience: int = 6,
        sigma: float = 2.0,  # deprecated (old std-band gate); kept for call-compat
        alpha: float = 0.05,
        min_effect: float = 0.5,
        baselines_path: str = "results/baselines.json",
        incumbent_name: str = "cubed",
        train_fn: Optional[Callable] = None,
        eval_fn: Optional[Callable] = None,
        detector_config: Any = None,
    ):
        self.budget = budget if budget is not None else Budget()
        self.registry = registry if registry is not None else RunRegistry()
        self.proposer = proposer  # may stay None until run(); lazily resolved
        self.timesteps_per_variant = int(timesteps_per_variant)
        self.train_seed = int(train_seed)
        # Training-seed replication (M4a): >1 seed trains one policy per seed and
        # aggregates their per-training-seed means, isolating the reward effect
        # from training-seed noise. Default = single seed (unchanged behaviour).
        self.train_seeds = list(train_seeds) if train_seeds else [self.train_seed]
        self.runs_root = runs_root
        self.patience = int(patience)
        self.sigma = float(sigma)
        self.alpha = float(alpha)
        self.min_effect = float(min_effect)
        self.baselines_path = baselines_path
        self.incumbent_name = incumbent_name
        self.train_fn = train_fn if train_fn is not None else train_variant
        self.eval_fn = eval_fn  # None -> frozen-protocol evaluate (resolved lazily)

        # The frozen M2 protocol: never varied between variants within a session.
        self.protocol = EvalProtocol()

        # Axes currently considered degenerate neighborhoods; proposals avoid
        # them. Populated by M5's detectors via :meth:`check_degenerate`.
        self.banned_axes: Set[str] = set()

        # Thresholds for the M5 detectors (None -> library defaults).
        from rltetris.detectors import DetectorConfig
        self.detector_config = detector_config if detector_config is not None else DetectorConfig()

        # Current incumbent EvalResult, kept in sync for the degeneracy
        # detectors (efficiency-regression compares against it).
        self._incumbent_result: Optional[EvalResult] = None

    # -- M5 hook ----------------------------------------------------------

    def check_degenerate(self, eval_result: EvalResult, train_outcome: Optional[TrainOutcome]) -> List[str]:
        """Return failure-signature strings for degenerate/gaming behaviour.

        Runs the M5 detectors (overlap-gap integrity, validity collapse, policy
        collapse via bbox compaction, efficiency regression, NaN/inf blowup --
        see :mod:`rltetris.detectors`) against the candidate, the current
        incumbent, and the training outcome. Any non-empty return causes the
        decide step to auto-reject the variant as ``"degenerate"`` and add the
        mutated axis to :attr:`banned_axes` so the next proposal moves away from
        that reward-config neighborhood.
        """
        from rltetris.detectors import run_detectors, DegenerateInputs

        return run_detectors(
            DegenerateInputs(
                candidate=eval_result,
                incumbent=self._incumbent_result,
                train_outcome=train_outcome,
            ),
            self.detector_config,
        )

    # -- internals ---------------------------------------------------------

    def _resolve_proposer(self):
        if self.proposer is None:
            # Lazy import: propose.py is developed in parallel; the loop must
            # remain importable/testable (with an injected stub) without it.
            from rltetris.propose import Proposer

            self.proposer = Proposer(rng_seed=self.train_seed)
        return self.proposer

    def _resolve_eval_fn(self):
        if self.eval_fn is None:
            from rltetris.evaluate import evaluate

            self.eval_fn = evaluate
        return self.eval_fn

    def _train_and_evaluate(self, config, run_dir, variant_id, eval_fn):
        """Train + evaluate a variant, replicated over ``self.train_seeds``.

        Single seed -> the eval result is returned unchanged (per_seed_efficiency
        stays the per-eval-seed vector). Multiple seeds -> one policy per seed is
        trained and evaluated, and the results are pooled by
        :func:`aggregate_replicates` so the win-gate sees per-training-seed means.
        Returns ``(candidate_eval_result, representative_train_outcome)``."""
        from rltetris.evaluate import aggregate_replicates

        results = []
        first_outcome = None
        for s in self.train_seeds:
            seed_dir = run_dir if len(self.train_seeds) == 1 else os.path.join(run_dir, f"seed{s}")
            model, outcome = self.train_fn(
                config,
                self.timesteps_per_variant,
                seed_dir,
                seed=s,
                timeout_s=self.budget.per_variant_timeout_s,
                variant_id=(variant_id if len(self.train_seeds) == 1 else f"{variant_id}_s{s}"),
            )
            if first_outcome is None:
                first_outcome = outcome
            results.append(eval_fn(model, config, self.protocol))
        return aggregate_replicates(results), first_outcome

    def _load_incumbent(self):
        """Load the frozen baseline that seeds the session (PLAN.md: the cubed
        config at 23.36 is the real manually-tuned incumbent)."""
        with open(self.baselines_path) as f:
            data = json.load(f)
        result = EvalResult(**data["baselines"][self.incumbent_name])
        config = RewardConfig(**result.reward_config)
        return config, result

    def _budget_config(self) -> Dict[str, Any]:
        return {
            "max_wallclock_s": self.budget.max_wallclock_s,
            "max_variants": self.budget.max_variants,
            "max_total_timesteps": self.budget.max_total_timesteps,
            "per_variant_timeout_s": self.budget.per_variant_timeout_s,
            "kill_switch_path": self.budget.kill_switch_path,
            "timesteps_per_variant": self.timesteps_per_variant,
            "patience": self.patience,
            "alpha": self.alpha,
            "min_effect": self.min_effect,
        }

    @staticmethod
    def _status_line(variant_id: str, axis: str, cand: Optional[EvalResult],
                     comparison: Optional[Comparison], decision: str) -> str:
        if cand is not None and comparison is not None:
            return (
                f"[{variant_id}] axis={axis} "
                f"eff={cand.packing_efficiency:.3f}+/-{cand.packing_efficiency_std:.3f} "
                f"vs thr={comparison.threshold:.3f} -> {decision}"
            )
        return f"[{variant_id}] axis={axis} -> {decision}"

    # -- main entry ---------------------------------------------------------

    def run(self) -> Dict[str, Any]:
        """Run the bounded loop until a budget ceiling, the kill-switch, or
        patience-based convergence stops it. Returns a summary dict."""
        proposer = self._resolve_proposer()
        eval_fn = self._resolve_eval_fn()
        self.budget.start()

        incumbent_config, incumbent_result = self._load_incumbent()
        self._incumbent_result = incumbent_result

        self.registry.append({
            "record": "session_start",
            "budget_config": self._budget_config(),
            "incumbent_name": self.incumbent_name,
            "incumbent_config": incumbent_config.to_dict(),
            "incumbent_metrics": incumbent_result.to_dict(),
            "eval_protocol": {
                "seeds": list(self.protocol.seeds),
                "max_steps": self.protocol.max_steps,
                "deterministic": self.protocol.deterministic,
            },
        })
        print(
            f"[session] start incumbent={self.incumbent_name} "
            f"eff={incumbent_result.packing_efficiency:.3f}"
            f"+/-{incumbent_result.packing_efficiency_std:.3f}",
            flush=True,
        )

        n_variants = 0
        n_accepted = 0
        consecutive_non_accept = 0
        stop_reason: Optional[str] = None

        while True:
            # 1) budget gate (checked BETWEEN variants; per-variant timeout is
            #    enforced inside train_fn via timeout_s).
            ok, reason = self.budget.can_start_variant(
                self.timesteps_per_variant * len(self.train_seeds))
            if not ok:
                stop_reason = reason
                break

            # 2) propose from the CURRENT incumbent, avoiding banned axes.
            proposal = proposer.propose(incumbent_config, banned_axes=frozenset(self.banned_axes))
            parent_dict = incumbent_config.to_dict()  # parent at proposal time
            variant_id = f"v{self.registry.count():03d}_{proposal.axis}"
            run_dir = os.path.join(self.runs_root, variant_id)

            candidate = None
            comparison = None
            outcome: Optional[TrainOutcome] = None
            try:
                # 3+4) train (checkpointed, W&B-offline, timeout-guarded) and
                #      evaluate, replicated over training seeds (M4a).
                candidate, outcome = self._train_and_evaluate(
                    proposal.config, run_dir, variant_id, eval_fn
                )

                # 5) decide: degenerate check (M5 hook) then significance gate.
                signatures = self.check_degenerate(candidate, outcome)
                comparison = compare(incumbent_result, candidate,
                                     alpha=self.alpha, min_effect=self.min_effect)
                if signatures:
                    decision = "degenerate"
                    rationale = "degenerate signatures: " + "; ".join(signatures)
                    self.banned_axes.add(proposal.axis)
                elif comparison.wins:
                    decision = "accept"
                    rationale = comparison.rationale
                else:
                    decision = "reject"
                    rationale = comparison.rationale

                record = {
                    "record": "variant",
                    "variant_id": variant_id,
                    "parent": parent_dict,
                    "reward_config": proposal.config.to_dict(),
                    "axis": proposal.axis,
                    "hypothesis": proposal.hypothesis,
                    "metrics": candidate.to_dict(),
                    "decision": decision,
                    "rationale": rationale,
                    "timesteps": outcome.timesteps_completed,
                    "timed_out": outcome.timed_out,
                    "wall_clock_s": outcome.wall_clock_s,
                }

                if decision == "accept":
                    incumbent_config = proposal.config
                    incumbent_result = candidate
                    self._incumbent_result = candidate
                    n_accepted += 1
                    consecutive_non_accept = 0
                else:
                    consecutive_non_accept += 1

            except Exception:
                # 10) one bad variant must never kill the session.
                decision = "error"
                record = {
                    "record": "variant",
                    "variant_id": variant_id,
                    "parent": parent_dict,
                    "reward_config": proposal.config.to_dict(),
                    "axis": proposal.axis,
                    "hypothesis": proposal.hypothesis,
                    "metrics": candidate.to_dict() if candidate is not None else None,
                    "decision": "error",
                    "rationale": traceback.format_exc(),
                    "timesteps": outcome.timesteps_completed if outcome is not None else 0,
                    "timed_out": outcome.timed_out if outcome is not None else False,
                    "wall_clock_s": outcome.wall_clock_s if outcome is not None else None,
                }
                consecutive_non_accept += 1

            # 7) one audit record per iteration, with a budget snapshot.
            record["budget"] = self.budget.summary()
            self.registry.append(record)

            # 8) charge the budget with the ACTUAL completed timesteps.
            # Charge all training seeds (replication multiplies the cost).
            self.budget.record_variant(
                (outcome.timesteps_completed * len(self.train_seeds)) if outcome is not None else 0)
            n_variants += 1

            # 11) tail-able one-liner per variant.
            print(self._status_line(variant_id, proposal.axis, candidate, comparison, decision), flush=True)

            # 9) convergence: no significant win over the last `patience` variants.
            if consecutive_non_accept >= self.patience:
                stop_reason = (
                    f"patience exhausted: {self.patience} consecutive non-accept decisions"
                )
                break

        self.registry.append({
            "record": "session_end",
            "stop_reason": stop_reason,
            "n_variants": n_variants,
            "n_accepted": n_accepted,
            "final_incumbent_config": incumbent_config.to_dict(),
            "final_incumbent_efficiency": incumbent_result.packing_efficiency,
            "banned_axes": sorted(self.banned_axes),
            "budget": self.budget.summary(),
        })
        print(f"[session] end: {stop_reason} "
              f"(variants={n_variants}, accepted={n_accepted})", flush=True)

        return {
            "n_variants": n_variants,
            "n_accepted": n_accepted,
            "best": self.registry.best(),
            "final_incumbent_config": incumbent_config.to_dict(),
            "final_incumbent_efficiency": incumbent_result.packing_efficiency,
            "stop_reason": stop_reason,
            "budget": self.budget.summary(),
        }
