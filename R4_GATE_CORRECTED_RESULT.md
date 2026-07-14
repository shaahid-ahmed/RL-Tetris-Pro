# R4 Learnability Gate — CORRECTED — Result: **PASS (all three criteria)**

> Re-run after redefining the gate per the approved recommendation from the validity-discrepancy investigation. Same policy family as before (CUBED_BASELINE, seed 0, enriched overlap env, MlpPolicy) — the R1–R3 checkpoints weren't saved last time, so the policy was **retrained with identical config** and this time **saved** (`results/r4_models/{low,high}/`). Raw data: `results/r4_gate_corrected.json`. **No reward-search code touched. Sequential placement NOT implemented. Stopped for review.**

## Headline

The original R4 verdict — "training is completely inert" — was an artifact of a legality-blind success metric and a collapse test that couldn't tell narrow learning from no learning. Under a corrected gate, **the existing R1–R3 policy passes all three learnability criteria.** Per the pre-registered decision rule ("only if the corrected gate still fails should sequential placement be considered"), **sequential placement is not the indicated next step.** Caveats below matter and are not swept under the rug.

---

## What changed in the gate (the three fixes you approved)

### 1. Success metric → legality-aware. **Chosen: option (a).**

`legal_efficiency`: an episode contributes its `union/bbox` packing efficiency **only if its final layout is valid** (collision-free); an **invalid episode contributes a fixed penalty of 0.0** instead of its raw score. C1 and C3 now decide on this metric (`rltetris/evaluate.py` `evaluate()` + `compare(metric="legal_efficiency")`). Raw efficiency and validity_rate are still computed and reported.

**Why (a) over (b) and (c):**
- It is a **single scalar**, so it drops straight into the existing `compare()` win-gate with no restructuring, **and** it is directly reusable as the objective for the eventual reward search (recommendation #3 of the investigation: align reward and metric on *legal coverage*). (b) and (c) would each require a second scalarization step later.
- With penalty 0, it converts the observed validity trend into a **monotonic, detectable coverage signal** (0.00 → 9.71 → 14.40), which is exactly what a learnability gate must be able to see.
- Not (b) `efficiency × validity`: a product of two noisy small-sample rates is harder to interpret and is dominated by whichever factor is near zero.
- Not (c) `validity as a separate gated criterion`: more transparent, but it leaves C1/C3 still deciding on the **legality-blind** raw efficiency — they'd stay blind. (a) fixes them at the source; I keep (c)'s benefit for free by still *reporting* raw efficiency and validity separately.

**Tradeoff (stated honestly):** (a) **fuses** "how much area is covered" and "how often the layout is legal" into one number, so the scalar alone cannot attribute a change to one axis. Mitigation: the gate JSON still reports raw `packing_efficiency`, `validity_rate`, and `union/bbox` separately, and keeps the validity non-regression guard. A second, smaller cost: `legal_efficiency` is **bimodal** per seed (0 for invalid, ~18 for valid), so its variance is large (std ≈ 7–9) — which is precisely why sample size matters (see fragility).

### 2. C2 collapse test → **state-dependence**, not primitive entropy.

The old C2 flagged "few move primitives" as collapse. The new C2 (`scripts/r4_gate.py` `state_dependence_stats`) probes the deterministic policy on 3,520 on-policy states across 4 held-out seeds and asks the question that actually separates *not learning* from *learning via a narrow behavior*:
- **distinct_actions ≥ 2** across probe states (it is not a single constant action), **and**
- **divergence_from_untrained ≥ 0.10** — fraction of probe states where the trained deterministic argmax differs from the *untrained random-init* policy (training actually shaped behavior).

Primitive/piece diversity, per-seed piece sets, and normalized entropy are kept as **reported diagnostics**, not pass gates. (Requirement (i) — "do metrics change with budget?" — is C1 at the primitive level and is left to C1, exactly as you noted.)

### 3. Checkpoints saved + union/bbox decomposed + larger n + fragility check.

Models now saved (`train_variant`, full intermediate checkpoints for the high model); `union_area` added to `honest_metrics`; eval raised from **n=8 to n=24**; and the C1/C3 verdicts are re-decided on the same models at n=8 to flag fragility.

---

## Per-criterion result (n=24, reported individually)

| | legal_efficiency | raw packing_eff | validity | 
|---|---|---|---|
| random | 0.00 ± 0.00 | 17.08 ± 1.20 | 0/24 |
| low (25k) | 9.71 ± 8.96 | 18.09 ± 0.89 | 13/24 |
| high (100k) | 14.40 ± 7.44 | 18.18 ± 0.96 | 19/24 |

| Criterion | Result | Detail |
|---|---|---|
| **C1** positive learning curve | **PASS** | legal_eff high 14.40 vs low 9.71, Δ=**+4.69**, Welch one-sided **p=0.030**. |
| **C2** no constant-action collapse (state-dependence) | **PASS** | distinct_actions=**5** (≥2), divergence_from_untrained=**0.54** (≥0.10). It is a learned, state-dependent function, not a constant. |
| **C3** beats the random floor | **PASS** | legal_eff high 14.40 vs random 0.00, Δ=**+14.40**, **p≈0.000**. |

Validity significance (Fisher exact, one-sided): random→high (0/24 → 19/24) **p≈0.000**; low→high (13/24 → 19/24) **p=0.062** (borderline). The continuous `legal_efficiency` metric detects the low→high gain (p=0.030) that the validity counts alone call borderline — the metric is more statistically powerful than the raw counts.

---

## Answering the three investigation requirements directly

### Requirement 3 — union vs bbox decomposition: the "pieces spread apart" inference is **REFUTED with data.**

| | union area | bbox area | initial bbox | compaction |
|---|---|---|---|---|
| random | 99,172 | 582,896 | 567,248 | −0.031 |
| low | 105,949 | 586,919 | 567,248 | −0.036 |
| high | 105,933 | 584,195 | 567,248 | −0.031 |

Random → trained: **union grew +6.8%** (99.2k → 105.9k) while **bbox stayed essentially flat (+0.2%)**. The earlier report guessed the policy avoided overlaps by *spreading pieces so bbox grew in proportion to union* — that is **wrong**. bbox is nearly constant across all three; the legality gain shows up as **union growth at fixed bbox** (removing overlaps un-double-counts area, so `union/bbox` rises modestly, 17.08 → 18.18). Note also compaction_ratio is ~−0.03 for **all** budgets including random: the policy does **not** compact — final bbox is ~3% *larger* than the initial layout regardless of training. **The policy learned overlap avoidance, not compaction, and it did so without spreading the bounding box.**

### Requirement 2 — what "distinct_pieces: 2" means under the new test: **genuine learning, but narrow and likely instance-specific.** (Investigated, not assumed.)

Across 3,520 probe states over 4 seeds, the deterministic policy touched only **2 distinct pieces** — per-seed piece sets `[[2],[2],[2,23],[2]]`: it moves **piece 2 almost exclusively**, using primitives up-coarse (2,508×), right-fine (1,009×), and a few rotations. It is:
- **Genuine learning, not collapse** — 5 distinct actions, primitive choice varies with state, it diverges from the untrained policy on 54% of states, and it raises validity across **24 different random initial layouts** (0 → 19/24) and **with budget** (13 → 19/24). A memorized single-layout fix could not lift validity across 24 unseen initializations. So it **generalizes across initial layouts of albano.**
- **But narrow and instance-specific in its piece choice** — it fixates on one particular piece (index 2 of the albano set) essentially regardless of state, rather than selecting whichever pieces overlap. This is a "nudge piece 2 up-and-right until things stop colliding" habit, not a general "separate overlapping pieces" policy. It would **likely not transfer to a different instance** with different geometry/indexing.

So distinct_pieces=2 is **consistent with genuine, within-instance-generalizable learning via a narrow behavior** — and **not** consistent with either (i) constant-action collapse or (ii) a memorized single-layout fix. C2 correctly passes it (it *is* learning); the narrowness is surfaced as a diagnostic, which is the right division of labor.

### Requirement 4 — sample size matters; **the C1 verdict is fragile at n=8.**

Re-deciding on the **same models** at the old n=8:

| | n=24 | n=8 |
|---|---|---|
| C1 (low→high) | **PASS** (Δ=+4.69, p=0.030) | **FAIL** (Δ=+4.37, not significant) |
| C3 (random→high) | **PASS** (Δ=+14.40) | **PASS** (Δ=+10.81) |

The C1 **effect** is nearly identical at both sizes (~+4.4 vs +4.7) — what changes is **significance**: because `legal_efficiency` is bimodal/high-variance, n=8 doesn't have the power to clear α=0.05, but n=24 does. **C3 is robust** (huge effect either way). **Flagged clearly: had we kept n=8, C1 would still read FAIL and we could again wrongly conclude "no learning curve." The larger sample was necessary and load-bearing for the C1 pass.**

---

## Verdict and recommendation

**Under a correctly-specified, legality-aware gate, the existing R1–R3 policy demonstrably learns** — it beats random, improves with budget, and is a state-dependent (not collapsed) function. The original "inert" conclusion was a measurement artifact, now corrected. Per the pre-registered rule, **sequential placement is not the indicated next step and has not been implemented.**

Three honest caveats for the review decision:
1. **The learning is legality, not tightness.** Raw packing efficiency barely moved (17.08 → 18.18, +1.1 pts); the entire strong signal is overlap avoidance (validity 0 → 79%). If the research goal is *tighter packs*, this policy is only at the "stops overlapping" stage.
2. **The behavior is narrow and probably instance-specific** (fixates on piece 2). It generalizes across albano initializations but likely not across instances — which multi-instance evaluation (PLAN_v2 M4e) would confirm or break.
3. **C1 passes only at n=24**, not n=8 — the gate's power depends on sample size given `legal_efficiency`'s bimodal variance.

**Suggested options for your decision (not acted on):**
- **(A)** Accept the gate as passed and proceed to the reward search (M4b–M4f), now using `legal_efficiency` as the objective — the substrate is learnable enough to search on.
- **(B)** Tighten the bar first — e.g. require the learning-curve/coverage gain to also show up in *raw* efficiency, or require multi-instance generalization — before declaring the substrate adequate.
- **(C)** Judge the narrow "one-piece" behavior insufficient and pursue a richer action/task formulation anyway (e.g. sequential placement) despite the formal pass.

No code committed. Awaiting your review.
