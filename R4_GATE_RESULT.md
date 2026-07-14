# R4 Learnability Gate — Result: FAIL (all three criteria)

> Run on the enriched (overlap) env after the R1–R3 redesign. Seed 0, budgets 25k/100k, frozen 8-seed protocol. Raw data: `results/r4_gate.json`. **No second fix attempted (per instruction) — stopped for review.**

## Per-criterion result (reported individually, not averaged)

| Criterion | Result | Numbers |
|---|---|---|
| **C1** positive learning curve | **FAIL** | high(100k) 17.62 vs low(25k) 17.85 → Δ = **−0.23**, p = 0.72. More training did not help (slightly worse). |
| **C2** no constant-action collapse | **FAIL** | deterministic policy used **1** distinct primitive (need ≥3): primitive 8 (fine-down) on **880/880** steps; only 2 distinct pieces; normalized entropy **0.00** (need ≥0.30). |
| **C3** beats the random floor | **FAIL** | high(100k) 17.62 vs random 17.60 → Δ = **+0.02**, p = 0.48. Indistinguishable from random. |

Efficiency was ~17.6% for random, 25k, and 100k alike — training is still inert, and the policy still collapses to a single constant action.

## Diagnosis: why the R1–R3 redesign did not fix it

**R1 and R2 did fix what they targeted.** The policy now has exact geometry (171-dim vector) and full agency (pick any piece + coarse/fine move). Observability and action expressiveness are no longer the bottleneck.

**A deeper cause remains, now measured:** the per-action reward signal is almost entirely flat. In a 500-step random rollout, **only 7% of single-piece nudges changed the bounding box or utilization at all** — the other 93% were completely inert (the moved piece is not on the bbox boundary, or the nudge doesn't change the extremal extent). Reward reflects the current layout every step (dense in level) but is **unaffected by 93% of actions** (flat in *effect*).

Consequences, matching the observed failures:
- PPO's advantage ≈ 0 for the vast majority of (state, action) pairs → no gradient to distinguish actions → the deterministic argmax collapses to one constant primitive (**C2**).
- With no usable signal, more training changes nothing (**C1**, **C3**): 100k ≈ 25k ≈ random.
- `ent_coef=0.01` keeps the *stochastic* policy's entropy up but does not move the *deterministic* argmax under a near-flat value landscape, so the collapse is still visible under deterministic evaluation (which is how C2 is measured).

**Root cause (best assessment):** this is a **task-structure / credit-assignment problem**, one level beyond the obs/action design R1–R2 addressed. The incremental single-piece-nudge MDP with an absolute bbox/utilization reward has a near-flat action-advantage landscape: moving one of 24 pieces a small amount rarely changes the objective, so 93% of actions carry no learning signal.

## Candidate directions for review (NOT attempted — awaiting decision)

These are options for the reviewer to choose among; per instruction no second fix was applied.
1. **Reformulate as sequential placement:** each action *places* a piece at an absolute pose (piece, x, y, θ). Every action then has a large, non-zero effect on the layout → dense credit. This is the standard nesting-RL framing and the most likely to make the substrate learnable.
2. **Dense delta-reward shaping:** reward the *change* in packing efficiency per step (potential-based shaping) rather than absolute utilization, so the 7% of actions that help get immediate, isolated credit. (Caveat: the 93% inert actions still yield zero signal — helps advantage cleanliness but does not fix sparsity.)
3. **Denser action effects:** larger/relative moves, moving toward the layout centroid, or multi-piece operations, so a single action reliably changes the objective.

My assessment: option 1 (sequential placement) addresses the root cause most directly; options 2–3 are partial mitigations of a task whose per-nudge signal is inherently sparse.
