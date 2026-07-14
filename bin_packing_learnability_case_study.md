# Diagnosing a Learnability Failure in a 2D Bin-Packing RL Agent
### A case study in not trusting the first negative result

## Setup

The task: train a PPO agent (Stable Baselines3) to pack 24 irregular polygons (the Albano
instance) into a bounding box, minimizing wasted area.^[The original codebase's
hardcoded instance was a hand-transcribed 22-polygon subset; all experiments described
here use the real 24-piece Albano instance loaded from XML, which superseded it.] The
original codebase had two
hand-tuned reward baselines (a "linear" and a "cubed" utilization reward) and no
systematic way to search the reward space or evaluate results honestly. The project's
first goal was to fix that: build a canonical environment, an honest evaluation harness,
and an autonomous reward-search loop, then use it to see whether a better reward
function than the hand-tuned baseline existed.

It didn't work on the first six attempts. Each failure looked like a different problem.
Only one of them was.

## Attempt 1: "The search didn't find anything better"

An autonomous loop proposed 3 reward-function variants, evaluated each against a
frozen cubed-reward baseline, and accepted none of them. Read at face value, this says
the hand-tuned baseline is already close to optimal.

**Why this wasn't trustworthy yet:** `RewardConfig` exposes six named terms, but only
roughly four are effectively independent search axes once redundancy between correlated
terms is accounted for. Three samples cannot meaningfully cover even a four-dimensional
space, and the loop's patience threshold (3 consecutive non-accepts) meant it could
plausibly stop after its first few unlucky proposals regardless of whether a better
reward existed. A negative result from an underpowered search is not evidence of
anything.

## Attempt 2: "The search was underpowered, so scale it up" — except a deeper check first

Before re-running a bigger search, a learning-curve sanity check was run as a
precondition. It found something worse than an underpowered search: **the policy
wasn't learning at all.**

- Training was bit-identical across a 4x range of timesteps (25k, 50k, 100k) — training
  budget was not a lever.
- The deterministic policy collapsed to a single constant action regardless of state.
- The observation was a 64x64 rendered image in which a single action moved the
  content by roughly 0.1% of the pixels — functionally invisible to a CNN.
- The observation never encoded *which* piece the agent was currently controlling,
  so the policy could not learn a targeted "move this piece" behavior even in principle.

No reward search can be meaningful on top of a substrate that cannot perceive what it
controls or the effect of controlling it. This was a structural problem one level below
the reward, not a search-budget problem.

## Attempt 3: Fix the substrate, re-check learnability — still fails, differently

The observation was replaced with an exact geometric vector (per-piece position,
size, rotation, an explicit "which piece is selected" flag), the action space was given
real agency (choose any piece, larger step sizes), and entropy regularization was added
to prevent premature collapse. A pre-registered gate (positive learning curve, no
constant-action collapse, beats a random floor) was defined *before* re-running, so the
criteria for success couldn't be quietly redefined after seeing the result.

The gate failed on all three criteria again. But the mechanism was different and more
precise this time: instrumentation showed **93% of individual piece-nudges had zero
effect** on the layout at all (the moved piece wasn't on the bounding-box boundary, or
the nudge didn't change the extremal extent, directly measured). With no usable gradient
on the vast majority of actions, PPO's advantage estimates were presumably near-zero
almost everywhere, an inferred consequence rather than a directly logged one, and the
policy collapsed to a single action for lack of any signal to distinguish alternatives.

This reframed the whole project: the incremental single-piece-nudge formulation is a
structurally bad fit for packing. Most small perturbations to one piece among 24 simply
don't move a global objective like bounding-box area. The natural fix — reformulating
as sequential placement, where every action places a piece and therefore has guaranteed
effect — was proposed but deliberately not implemented yet, pending one more check.

## Attempt 4: Before rebuilding the MDP, check whether the *gate* itself was broken

A rebuild of this size is expensive. Before committing to it, the raw gate output was
checked line by line — and a result buried in an unreported field contradicted the
headline "training is inert" conclusion: layout *validity* (fraction of collision-free
final layouts) rose monotonically with training budget, 0% (random) to 38% (25k) to 62%
(100k), while the *efficiency* metric stayed flat.

Two independent bugs were found, not one:

1. **The success metric was legality-blind.** Packing efficiency was computed as
   `union_area / bbox_area` for every layout, valid or not — an illegal, overlapping
   layout scored the same as a legal one. Whatever legality the policy was learning was
   invisible to the metric deciding pass/fail.
2. **The collapse test conflated "uses few move types" with "isn't learning."** The
   policy used one dominant move primitive throughout, which the original C2 criterion
   flagged as collapse — but a narrow, low-diversity behavior can still be real,
   state-dependent learning. The two are not the same thing, and the original test
   couldn't tell them apart.

## Attempt 5: Corrected gate passes — but a fragility check catches it leaning on a small sample

With a legality-aware metric and a state-dependence test in place of raw primitive
counting, a retrain of the same configuration (the original R1-R3 weights weren't saved,
so this was a fresh training run, not the identical artifact re-scored, this time with
checkpoints saved) passed all three criteria. Before accepting that at face value, the
same result was re-computed
at the original, smaller sample size (n=8) used earlier in the project. The learning-curve
criterion **flipped from pass to fail** at n=8 — nearly the same effect size (+4.69 at
n=24 vs +4.37 at n=8), but not enough power to clear significance. The larger sample (n=24) wasn't just nice to have; it was
load-bearing for the entire verdict. This is worth stating plainly rather than glossing
over: a result that flips on sample size alone deserves to be trusted less than one that
doesn't, even when the larger-sample version passes cleanly.

## Attempt 6: The decisive check — is "beats random" even the right bar?

One open question remained: the policy's improvement was narrow (it consistently acted
on one specific piece, index 2, almost regardless of state). Was that a real, generalizable
"find and fix whatever's wrong" heuristic, or an artifact specific to this training run?

A permutation test resolved it cleanly: shuffling which shape occupied index 2 didn't
change the policy's behavior — it still moved index 2, now holding a different shape
entirely. This is unambiguous: the policy learned to act on a **slot**, not a
**concept**. It never learned to identify or fix overlapping pieces; it learned to
nudge whatever sits at position 2.

That finding motivated one more check, and it was the one that mattered most: every
evaluation so far had compared the trained policy against a **random** floor. But every
one of the 24 initial layouts in this task starts already collision-free, zero overlaps,
so there was never anything to "fix" in the first place. The honest floor isn't random —
it's **doing nothing at all**. Measured against a true do-nothing baseline, the trained
policy was **strictly worse**: 19/24 valid final layouts versus 24/24 for taking no
action, and lower mean efficiency (18.18 vs 18.87). What the earlier rounds had read as
"the policy learned legality" was, more precisely, **validity surviving by
non-disturbance**: on the 19 seeds where the final layout stayed valid, it was because
the policy's minimal fixed habit (nudging slot 2) happened not to break what was already
fine, not because it detected or resolved anything. The entire "learning signal" the
gate had certified was an artifact of comparing against a strawman that looked bad only
because it actively scrambled an already-good starting layout.

## What this actually demonstrates

Six attempts, six different root causes, each looking like the previous fix had
solved the problem until the next check disproved it:

1. An underpowered search (real, but not the deepest problem)
2. A substrate that couldn't perceive its own actions (fixed)
3. A task structure where 93% of actions had no effect (identified, not yet fixed)
4. A success metric blind to the exact property that had actually improved (fixed)
5. A gate whose pass/fail flipped on sample size alone (caught, not swept under the rug)
6. The wrong comparison floor, which made a net-negative policy look like a positive
   result (the decisive finding)

The methodologically important part isn't any single fix — it's that each fix was
checked against the possibility that it hadn't actually worked, rather than accepted
because it produced the answer the project wanted. The permutation test in particular
is worth calling out on its own: shuffling an identity to separate "learned a concept"
from "learned an address" is a small, cheap experiment that produced an unambiguous
answer, exactly the kind of check that's easy to skip under time pressure and expensive
to have skipped.

**Current status:** the incremental single-piece-nudge MDP is confirmed, with direct
evidence, to be an inadequate formulation for this task — not because of a bug that
can be patched, but because, from an already-valid start under a near-flat action-
advantage gradient, the best policy PPO can actually reach is close to inaction. The
reward's true optimum (a tight, fully legal pack) is unreachable under this formulation,
not close to inaction itself, PPO simply never finds a gradient toward it. The next
step is a genuine reformulation (sequential
placement, where every action places a piece and therefore has guaranteed effect on the
objective), built as a fresh milestone with the lessons from this arc applied from the
start: a legality-aware metric and a correct do-nothing floor from day one, not
discovered three rounds in.