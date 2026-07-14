# Generalization probe of the R4 high (100k) policy — read-only

> Prompted by the two open questions before choosing option A (proceed to reward search) vs B (require more evidence). No retraining; the saved `results/r4_models/high/model.zip` is loaded and evaluated. Raw data: `results/generalization_probe.json`. **The finding is unfavorable to proceeding. Reported plainly.**

## Headline (the decisive fact)

The gate compared the trained policy against a **random** floor. That is the wrong floor. On this task **every initial layout is already collision-free**, so the honest floor is a policy that **does nothing**. Measured against it:

| policy (albano, n=24) | validity | mean packing_eff | mean utilization |
|---|---|---|---|
| **do-nothing (NOOP)** | **24/24** | **18.87** | **18.87** |
| random | 0/24 | 17.08 | 18.38 |
| high (100k) | 19/24 | 18.18 | 18.31 |

**The trained policy is strictly worse than doing nothing — on validity (19 vs 24) and on efficiency (18.18 vs 18.87).** Its "learning" beats only the random strawman, which looks terrible solely because it scrambles a layout that started valid. The certified learnability signal is real but degenerate: it is a near-no-op that is net-negative versus a true no-op.

---

## Q1 — piece-2 fixation: does it track the overlap source, or is it index-fixation?

**Neither of the two proposed hypotheses holds, because the premise is false: there are no initial overlaps.**

- **All 24 eval initial layouts are collision-free** — `init_valid=True`, 0 overlapping pairs, empty `init_involved` on every seed (rejection sampling in `_initialize_random_positions` succeeds for all 24 pieces). So there is **no "overlap source" to track**; the "sensible overlap-source heuristic" hypothesis is moot.
- The policy fixates on **index 2 as a fixed slot.** Its dominant moved piece is index 2 on **23/24** seeds (seed 1011 is the lone exception, index 12); it selects index 2 ~18,284 of ~21,120 total steps. On 16/24 seeds it *only* ever moves index 2; the rest add a couple of incidental pieces (12, 23, 16…).
- **The permutation test proves it is index-specific, not shape/geometry-specific.** When the shape→index assignment is shuffled (index 2 now holds a *different* shape — old shape 18), the policy **still** moves index 2 dominantly (16,137×). It learned "output piece index 2," not "find and move a particular shape or an overlapping piece."
- **Validity is preserved by minimal disturbance, not overlap resolution.** The policy parks index 2 in a corner (repeated up-coarse/right-fine until clamped) and leaves the other 23 pieces exactly where rejection-sampling placed them (collision-free). On the 5/24 seeds where it goes invalid (1001, 1002, 1007, 1016, 1017), its *own* extra movement is what *creates* the overlaps.

**Answer:** it fixates on index 2 as a constant output slot (confirmed by permutation), and its validity comes from *not disturbing* an already-valid layout — not from any overlap-source heuristic. There are no initial overlaps to be sensible about.

## Q2 — does validity improvement transfer to an unseen 24-piece instance?

Two unseen instances built without retraining (same 24-piece shape/action space): **permuted** albano (same shapes, shuffled indices) and **jittered** albano (per-piece anisotropic rescale → new geometry). Compared high vs random vs the initial layout:

| instance | initial valid | random final | high final | skill gap (high−random) |
|---|---|---|---|---|
| albano (reference) | 24/24 | 0/24 | 19/24 | +19 |
| permuted albano | 24/24 | 0/24 | 17/24 | +17 |
| jittered albano (new geometry) | 24/24 | 0/24 | 17/24 | +17 |

**The improvement "transfers" fully — but that transfer is trivial and is evidence *against* real skill, not for it.** On every instance the initial layout is already 24/24 valid, so a policy that mostly holds still preserves it regardless of geometry, while random destroys it. The +17/+19 gap is "near-no-op beats maximal-scramble," which is instance-independent by construction. It is **not** "narrow but real packing skill that generalizes," and it is **not** "one memorized single-layout fix" either — it is a **geometry-independent do-almost-nothing habit** that clears a strawman floor on any instance whose start state is legal. (And, as the headline shows, it does not even clear the honest do-nothing floor.)

---

## Why this happens (mechanism)

The cubed reward is `(sum_area/bbox × 100)³`. The initial random-but-valid layout already sits at ~18.9% utilization with lots of empty canvas, and any small nudge barely changes bbox or utilization — the action-advantage landscape is near-flat (the same sparsity the first R4 diagnosis found). With no gradient toward tighter packing, PPO settles on a mild "nudge index 2" behavior. That behavior is *slightly worse than inaction*, and it beats random only because random maximally disperses pieces into overlaps. Legality was never rewarded; it appeared only as a byproduct of not scrambling — and the byproduct is weaker than simply not moving.

## Recommendation — unfavorable to option A

**Do not proceed to the reward search on this substrate as configured.** The corrected gate's PASS is valid on its own criteria, but its C3 floor (random) is a strawman; the correct floor is do-nothing / the initial layout, and **the policy fails to beat it** (19/24 & 18.18 vs 24/24 & 18.87). Concretely, before any reward search is meaningful:

1. **Fix the floor.** C3 (and the whole gate) must require beating a **do-nothing / initial-layout baseline**, not random. Under that floor the current policy does not pass. This is a gate-definition bug one level deeper than the legality-blindness we already fixed.
2. **Fix the task, not just the gate.** A start-valid task with a near-flat utilization gradient has a trivial do-nothing optimum, so no reward tweak within the current `RewardConfig` space can manufacture a learnable signal — the substrate cannot distinguish real skill from inaction. Making do-nothing *sub-optimal* requires a structural change: e.g. **start from an unplaced/overlapping state** (so the policy must actively achieve legality and coverage), or the **sequential-placement formulation** (each action places a piece, every action has large effect), or a fixed-board strip-packing objective. This points to option B/C, not A.

I did **not** implement any of these, retrain, touch the reward-search code, or implement sequential placement. Stopping for review.
