# Learnability Diagnosis — the RL substrate does not learn

> Status: **diagnosis only, no code changed.** Produced after the PLAN_v2 M4-enrich learning-curve check surfaced that training is inert. This report characterizes the failure and specifies a concrete redesign for review *before* any further code is written. It supersedes the premise of PLAN_v2 M4b–M4f (reward search), which cannot be meaningful until the issues below are fixed.

## Verdict

The environment/policy design cannot learn a packing policy. Under deterministic evaluation the trained policy collapses to a **single constant action**, training is **completely inert** (4× more timesteps changes nothing), and the observation is **near-static and blind to what the agent controls**. Reward design is therefore moot: no reward can be optimized by a policy that cannot perceive the state it acts on. This is the same "inadequate foundation" failure the original diagnosis flagged, one level deeper — now in the RL substrate itself, not the search.

## Evidence (all measured this session)

### E1 — Training is inert
Cubed reward, enriched (overlap) env, evaluated over the frozen 8-seed protocol at three budgets:

| timesteps | packing_eff | std | util | overlap_gap | validity |
|---|---|---|---|---|---|
| 25,000 | 22.44 | 1.59 | 23.36 | 2.11 | 0.00 |
| 50,000 | 22.44 | 1.59 | 23.36 | 2.11 | 0.00 |
| 100,000 | 22.44 | 1.59 | 23.36 | 2.11 | 0.00 |

Bit-identical across a 4× range. Training timesteps are not a lever. (`results/learning_curve.json`.)

### E2 — The deterministic policy is a single constant action
Action histogram over a 300-step deterministic rollout (actions: 0=noop, 1=left, 2=right, 3=up, 4=down, 5=cw, 6=ccw):

- **Untrained** policy: `{3: 300}` — always "up".
- **Trained (25k)** policy: `{2: 300}` — always "right".

Training only swaps *which* constant action is emitted; it never produces a state-dependent policy. A constant action under round-robin selection just drifts every piece the same direction (pile against one wall), which is why efficiency lands at a mediocre but nonzero ~22%.

### E3 — The observation is near-static
`move_step = 5` world units maps to **0.4 px** in the 64×64 observation (scale 64/800 = 0.08). Over 20 steps, mean per-step change was **~5 of 4096 pixels (0.1%)**, with several steps changing **zero** pixels. The CNN sees essentially the same frame every step → no usable gradient → collapse.

### E4 — The observation is blind to the selected piece
`_observation()` (rltetris/env.py) draws every polygon in its own color but **never references `self.selected_index`**; selection advances round-robin in `step()` (env.py:194). The agent controls one piece per step but the observation contains no signal indicating *which* piece that is. The policy cannot learn a targeted "move this piece here" behavior because it cannot perceive which piece it is moving.

## Root-cause analysis

The failure is over-determined — several independent design choices each block learning:

1. **State is unobservable in two ways.** (a) The selected piece is not encoded (E4), so the action's target is hidden. (b) Per-step effects are sub-pixel (E3), so the consequence of an action is invisible frame-to-frame. A policy that can perceive neither what it controls nor the effect of controlling it cannot improve.
2. **Image observation is a lossy proxy for a low-dimensional geometric state.** The true state is ~24 pieces × (x, y, rotation) plus which is selected — a small vector. Rendering it to a 64×64 image and asking a CNN to recover geometry from near-static pixels is strictly harder and information-losing.
3. **Deterministic argmax + weak signal → constant-action collapse.** With almost no learning signal, the policy's argmax is dominated by a single action across all states (E2). No entropy pressure keeps the policy from collapsing.
4. **Round-robin selection removes agency.** The agent cannot choose which piece to move; it only nudges whichever piece the cycle presents. Even a perfect controller is limited to a fixed cyclic schedule.

These are all **upstream of the reward**. PLAN_v2 M4a (the corrected Welch gate + training-seed replication) remains valid and is complete; PLAN_v2 M4b–M4f (reward-space search) are premature until a policy that actually learns exists.

## Concrete redesign spec (for review — not yet implemented)

### R1 — Observation: switch to a geometric vector + MlpPolicy (primary recommendation)
Replace the 64×64 image with a fixed-length vector state, e.g. per piece `(x_norm, y_norm, w_norm, h_norm, sin θ, cos θ, selected_flag)` plus globals `(bbox_w_norm, bbox_h_norm, step_frac)`. For 24 pieces that is ~24×7 + 3 ≈ 171 dims. Use `MlpPolicy`.
- Fixes E3 (exact geometry, no sub-pixel loss) and E4 (explicit `selected_flag`).
- Far more sample-efficient for this low-dimensional problem.
- *Alternative if an image is required:* add a dedicated channel highlighting the selected piece, and raise effective action magnitude/observation resolution so per-step change is ≥ a few px. Less preferred.

### R2 — Actions: make effects perceptible and give the agent selection agency
- Increase translation granularity so one action produces a visible, non-trivial change (e.g. step ≈ 2–5% of canvas, or a two-scale coarse/fine action set), **or** move to a continuous action `(dx, dy, dθ)` for the selected piece.
- Let the agent **choose which piece to act on** (selection as part of the action or a separate head) instead of round-robin — restores agency (root cause 4).

### R3 — Training config: prevent premature collapse
- Set `ent_coef` > 0 (e.g. 0.01) so the policy retains exploration and does not collapse to a constant action; tune with `n_steps`/`n_epochs` for the new observation.

### R4 — Learnability gate (must pass before resuming reward search)
Reward design only becomes meaningful once the substrate demonstrably learns. Pre-register these acceptance criteria:
1. **Positive learning curve:** packing efficiency at 100k timesteps exceeds 25k by a margin that clears the M4a Welch+effect-size gate (not bit-identical as in E1).
2. **No constant-action collapse:** deterministic-rollout action entropy above a floor (policy uses ≥ 3 distinct actions materially).
3. **Beats the untrained/random floor** by a significant, practically meaningful margin under the frozen protocol.
Only when R4 holds do PLAN_v2 M4b–M4f (effective-axis search) test a real hypothesis.

## What was NOT changed
No source files were modified for this diagnosis. The env enrichment (allow_overlap) and M4a (Welch gate + training-seed replication) completed earlier this session remain in place and tested; they are unaffected by — and orthogonal to — this finding. The redesign in R1–R4 is proposed, not implemented, pending review.
