# PLAN.md — Autonomous Reward-Design Research Loop for RL-Tetris-Pro

> Ground truth for the current state is `SPEC.md`.

## Context

Today, reward design in this project is manual: a human edits the `step()` method's reward line, reruns a training script, eyeballs a printed "best score," and repeats. `SPEC.md` documents the consequences — two divergent env copies with two different hand-tuned rewards (`gym_env.py`: linear ratio; `model_ppo.py`: cubed ratio), **no recorded results at all**, no checkpointing, no reproducibility (unused `seed`), a non-terminating outer loop, and a reward metric that can be gamed because it sums individual polygon areas without penalizing overlap.

The goal is to convert this into an **autonomous research loop**: propose reward-function variants programmatically, train and evaluate each under a frozen protocol, decide whether to keep exploring or converge, and log the reasoning so the whole session is auditable afterward — all bounded by a hard budget so a long unattended run cannot spiral in cost or time.

Three decisions are already made (confirmed with the user):
- **Tracking:** Weights & Biases in **offline mode** (`WANDB_MODE=offline`) — structured logging, no credentials needed to start, syncable later.
- **Env/algo:** **Consolidate the two forks into a single parameterized PPO environment.** The manual rewards become specific configs of it.
- **Budget:** enforce **both** a wall-clock ceiling **and** a variant/timestep ceiling; the run halts at whichever is hit first.

Milestones are ordered so each one's prerequisites exist before it begins.

---

## Milestone 1 — Canonical parameterized PPO environment  ⟵ **START HERE**

**This is the single first piece of instrumentation to build, before anything else.** Rationale: "propose reward variants programmatically" is meaningless until the reward is a *data object* you can vary by value rather than by editing source. Consolidating the two forks also removes the fork ambiguity so there is exactly one env to track, checkpoint, and compare. Every downstream milestone (tracking schema, eval baseline, the loop) references this reward-config object, so nothing downstream can be built first.

- **Consolidate** `gym_env.py` + `model_ppo.py` into one `MovingPolygonsEnv` (PPO, `CnnPolicy`). Kill the duplication; delete/retire `model.py` (orphaned Actor/Critic, per SPEC §1.5).
- **Introduce a `RewardConfig` dataclass** — the reward becomes a weighted sum of named terms, all read from config, none hardcoded:
  - `util_weight`, `util_exponent` (raw utilization ratio, optionally raised to a power)
  - `overlap_penalty_weight`, `overlap_mode` ∈ {`pairs`, `area`}
  - `dist_weight` (the commented-out `max_dist` term from SPEC §2.2)
  - `bbox_shrink_weight` (bonus/penalty on bbox change vs previous step, from SPEC §2.2)
  - `terminal_bonus`, `invalid_penalty`
  - The **two existing manual rewards are exactly two configs**: linear = `{util_weight:1, util_exponent:1, rest:0}`; cubed = `{util_weight:1, util_exponent:3, rest:0}`. This is what makes honest baseline comparison possible.
- **Fix episode semantics** (SPEC §4): define a real episode horizon (`max_steps_per_episode`) instead of `gym_env.py`'s one-step "episodes."
- **Wire real seeding** through the unused `reset(seed=...)` (seed `np`, `random`, `pygame`) for reproducibility.
- **Headless-safe construction:** remove the unconditional `pygame.display.set_mode` and hardcoded `device='cuda'`; support `SDL_VIDEODRIVER=dummy` and CPU fallback so the loop runs unattended.
- Expose the env behind an `if __name__ == "__main__"` guard / importable factory (currently training runs on import — SPEC §5).

**Exit criteria:** one env, constructable headless on CPU or GPU, whose reward is fully determined by a `RewardConfig`; the two legacy rewards reproduce as configs; a fixed seed yields identical rollouts.

---

## Milestone 2 — Honest evaluation harness + baseline reproduction

Depends on M1. Defines the success metric and the anti-cherry-pick protocol **before** any variant is proposed.

**Metric definitions (separating what's optimized from what's scored):**
- `space_utilization%` = Σ(piece areas) / bbox_area — the original, *gameable* metric (SPEC §2.1).
- `packing_efficiency%` = `unary_union(pieces).area` / bbox_area — overlap-corrected via Shapely; **cannot** be inflated by overlapping pieces. This is the **primary** honest metric.
- `overlap_gap` = `space_utilization − packing_efficiency` — ≈0 for valid layouts, large when the policy is gaming utilization by overlapping (feeds M5).
- `validity_rate` = fraction of eval episodes whose final layout is collision-free.
- `placement_time` = wall-clock per eval episode (the README's third claimed metric, currently uninstrumented).

**Frozen, pre-registered eval protocol (no cherry-picking):**
- Fixed set of `K` eval seeds, fixed `max_steps`, **deterministic** policy (`predict(deterministic=True)`), decided once and never changed between variants.
- Every variant is scored as **mean ± std over the K seeds**, never a single best episode (the current scripts report only the best — SPEC §3).
- **A variant only "wins"** if `validity_rate ≥ incumbent` **and** `packing_efficiency` beats the incumbent by more than the noise band (default: incumbent mean + 2σ pooled).
- **Baseline must be re-established, not assumed:** SPEC §3 confirms *no prior number exists*. So M2's first action is to run the two legacy reward configs (linear, cubed) through this exact protocol and **freeze their metric vectors** as the baseline to beat. This is the "existing manually-tuned result," measured honestly for the first time.

**Exit criteria:** a `evaluate(policy, reward_config) -> metrics` function; frozen baseline metric vectors for linear + cubed rewards committed to the run registry.

---

## Milestone 3 — Experiment infrastructure: tracking, checkpointing, budget guardrails

Depends on M1–M2. This is the "safe to run unattended" layer; it must exist before the loop.

- **W&B offline** (`WANDB_MODE=offline`): one run per variant, logging `RewardConfig`, training curves, and the full M2 metric vector. No credentials required to start; syncable afterward.
- **Append-only run registry** (local JSONL/SQLite): every variant ever tried — id, parent id, config, hypothesis, metrics, decision, rationale, timestamp. Losers are **never deleted** (audit + anti-cherry-pick).
- **Checkpointing:** SB3 `CheckpointCallback` every N steps + a final save per variant, into per-run directories (fixes SPEC §4: no checkpointing, shared overwrite paths, `model.save` commented out). Resume support so an interrupted variant continues rather than restarts.
- **Hard budget guardrails (both ceilings, halt on first hit):**
  - Global wall-clock ceiling **and** global (variants × timesteps) ceiling.
  - Per-variant timeout so one hung training run can't consume the whole budget.
  - Budget check between variants; a kill-switch file that halts cleanly after the current variant.

**Exit criteria:** launching a variant produces a tracked, checkpointed run; the budget accountant can refuse to start a new variant and stop the session cleanly.

---

## Milestone 4 — The autonomous experiment loop

Depends on M1–M3. The propose → run → evaluate → decide → log cycle.

1. **Propose:** start from the incumbent-best config; apply a **bounded mutation** (initially one weight/exponent at a time; later small combinations). Record a natural-language **hypothesis** ("raising `overlap_penalty_weight` should lift `validity_rate` at small utilization cost").
2. **Run:** train PPO for `T` timesteps with checkpointing, inside the budget.
3. **Evaluate:** run the frozen M2 protocol → metric vector.
4. **Decide:** apply the M2 significance gate vs the incumbent; accept (new incumbent) or reject. Log accept/reject **with rationale**.
5. **Explore-vs-converge:** continue while budget remains **and** improvement continues; **converge** when budget hit, OR no significant win over the last `patience` variants, OR `packing_efficiency` plateaus within the noise band.
6. **Audit log:** append one JSONL record per iteration (`variant_id`, `parent`, `config`, `hypothesis`, `metrics`, `decision`, `rationale`, `timestamp`) so the session is reconstructable — not a black box.

**Exit criteria:** a single command runs the bounded loop end-to-end unattended and produces a full audit trail + incumbent-best model.

---

## Milestone 5 — Self-correction & anti-gaming checkpoints

Woven into M4's decide step; grouped here for clarity. **Degenerate/gaming signals** (any → auto-reject the variant, log the failure signature, and bias the next proposal away from the offending region):

- **Reward hacking via overlap:** high `space_utilization` but low `packing_efficiency` → large `overlap_gap`. The classic exploit of the SPEC §2.1 metric.
- **Validity collapse:** `validity_rate` drops below the baseline floor.
- **Reward ↑ but efficiency flat/↓:** optimizer climbing a proxy, not the goal.
- **Policy collapse:** near-zero action entropy, or final bbox ≈ initial bbox (agent stopped moving pieces).
- **Numeric blowup:** NaN/inf reward → guardrail halts the variant immediately.

**Response when triggered:** auto-reject, record the failure signature in the registry, and in the next proposal move away from that reward-config neighborhood (e.g., if raising `util_exponent` induced overlap gaming, tighten `overlap_penalty_weight` or cap the exponent). If a whole neighborhood is degenerate, fall back to the incumbent and mutate a different axis.

**Exit criteria:** each of the above signals has a concrete detector in the evaluate step and a defined proposal-side response; triggering one is visible in the audit log.

---

## Milestone 6 — Session rollup (optional, low priority)

After the loop halts: auto-generate a summary from the registry — baseline vs best, the winning `RewardConfig`, the improvement with its noise band, and the honest caveat that all numbers are on the fixed 22-polygon instance. A Matplotlib figure of `packing_efficiency` across variants (the README claims visualizations that SPEC §3 confirms don't exist).

---

## Frozen baselines (M2 result — `results/baselines.json`)

Trained at 50k timesteps, seed 0, CPU; evaluated over 8 fixed seeds under the frozen protocol. Metric = packing efficiency % (= space utilization here, since the layout is collision-free by construction; `overlap_gap` was 0.0 everywhere, validity 1.00 everywhere).

| Policy | Efficiency % (mean ± std) |
|---|---|
| random (untrained floor) | 18.39 ± 0.58 |
| **linear** reward (`ratio`) | 18.37 ± 0.95 |
| **cubed** reward (`ratio³`) | **23.36 ± 0.99** |

Notable honest findings: the **linear baseline is statistically indistinguishable from a random policy** at this budget (it learned nothing useful), while the **cubed reward is the real manually-tuned baseline to beat: 23.36 ± 0.99**. Under the M2 win-gate (`incumbent + 2σ`), a new variant must exceed roughly **25.3%** mean efficiency to count as beating cubed. The incumbent that M4 starts from is therefore the cubed config at 23.36.

## Dependency order (must-exist-before)

```
M1 (parameterized env)  →  M2 (eval + baseline)  →  M3 (tracking/ckpt/budget)  →  M4 (loop)  →  M5 (self-correction, inside M4)  →  M6 (rollup)
```

---

## Resolved parameters

- **Budget ceilings (halt on first hit):** ~6h wall-clock, ~20 variants, ~50k timesteps/variant, ~1M global timestep cap.
- **Compute target:** auto-detect (`cuda` if available else `cpu`) — replaces the hardcoded `device='cuda'`.
- **Episode horizon (`max_steps_per_episode`):** 880 (22 polygons × ~40 transforms each).
- **File strategy:** keep `gym_env.py`, `model_ppo.py`, `model.py` untouched (originals preserved for reference); build the parameterized system as a **new module/package** alongside them. No deletions.
- **"Beat baseline" gate:** incumbent mean + 2σ pooled (default).
- **Problem instance scope (resolves open Q5):** load the *real* ESICUP **albano** instance from `data/albano/albano.xml` via `rltetris/datasets.py` — 8 distinct pieces, quantities `[2,2,4,4,4,4,2,2]` = **24 physical pieces**, board 29000×4900. The repo's old hardcoded 22 polygons were a hand-transcription of this instance and are retained only as an offline fallback. **We keep the bounding-box-minimization objective and scaled canvas (not the benchmark's fixed-board strip-packing objective)**, so utilization numbers here are deliberately **not** comparable to published albano results. Loader also supports the other 17 ESICUP instances by name for possible later generalization checks.
- **`packing_efficiency` operationalization:** union-area / bbox_area.
