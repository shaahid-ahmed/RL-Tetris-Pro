# Investigation: the validity discrepancy in the R4 gate

> Read-only investigation prompted by a monotonic validity improvement in the R4 rationale strings (random 0.00 → 25k 0.38 → 100k 0.62) that contradicts the "training is completely inert" verdict. **Nothing fixed. Findings only.**

## The observation being investigated

From `results/r4_gate.json`:

| | packing_efficiency | validity_rate (valid episodes / 8) |
|---|---|---|
| random | 17.60 ± 0.94 | 0.00 (0/8) |
| trained 25k | 17.85 ± 0.78 | 0.38 (3/8) |
| trained 100k | 17.62 ± 0.65 | 0.62 (5/8) |

Efficiency is flat; validity rises **monotonically 0 → 3 → 5** valid episodes out of 8.

---

## Q1 — Is packing_efficiency computed independently of validity? **YES.**

`env.honest_metrics()` (rltetris/env.py:316-339):
```python
union_area = unary_union(geoms).area
packing_efficiency = (union_area / bbox_area) * 100.0 if bbox_area > 0 else 0.0
overlap_pairs, _ = self._overlap(compute_area=False)
return {
    ...
    "packing_efficiency": packing_efficiency,
    "overlap_pairs": overlap_pairs,
    "is_invalid": overlap_pairs > 0,   # <-- a SEPARATE field
    ...
}
```
- `packing_efficiency` is `union_area / bbox_area`, computed **for every layout, valid or not** — an overlapping (illegal) layout still receives a score; the metric never zeroes out or penalizes invalidity.
- Overlap does **not inflate** it (union counts overlapped area once), but legality is a **separate** boolean (`is_invalid`) that the efficiency number does not encode.
- `evaluate()` collects the two independently (rltetris/evaluate.py:125 `effs.append(m["packing_efficiency"])`, :129 `valids.append(0.0 if m["is_invalid"] else 1.0)`).
- The win-gate `compare()` decides on **efficiency only** (evaluate.py:241, `mean_diff = candidate.packing_efficiency - incumbent.packing_efficiency`); validity appears solely as a **non-regression guard** (evaluate.py:244) — a validity *improvement* is never rewarded, only printed in the rationale (evaluate.py:268).

**So the gate's success signal is blind to legality.** A monotonic validity gain is invisible to the C1/C3 win decision by construction.

## Q2 — Is C2 deterministic while C1/C3 are stochastic? **NO — both are deterministic.** (Hypothesis refuted.)

- `EvalProtocol.deterministic` default is `True` (evaluate.py:43).
- C1/C3 path: `evaluate()` → `_run_episode()` calls `model.predict(obs, deterministic=protocol.deterministic)` (evaluate.py:97) → **deterministic=True**.
- C2 path: `primitive_stats()` calls `model.predict(obs, deterministic=True)` (scripts/r4_gate.py:53) → **deterministic=True**.

Both criteria evaluate the same deterministic-argmax policy. **The discrepancy is not an evaluation-mode artifact.** The proposed explanation #2 is false and should be discarded.

## Q3 — What this means for the verdict

**"Training is completely inert" is FALSE.** The validity improvement is real learning that the efficiency-only success metric cannot see.

- Statistical check on the validity counts (Fisher exact, one-sided): **random 0/8 vs trained-100k 5/8 → p = 0.0128** (significant). The single 25k→100k step (3/8→5/8) is not significant alone (p = 0.31, n=8), but the full monotonic trend 0→3→5 plus the significant random-vs-trained gap refutes "inert." `validity_rate` is defined as the fraction of episodes with **zero overlapping pairs** (is_invalid = overlap_pairs > 0), so this improvement is specifically **overlap/illegality avoidance**: the trained policy produces collision-free final layouts far more often than random.
- **Why efficiency stays flat while validity rises (inference, not directly measured):** `packing_efficiency = union/bbox` and legality are independent axes. Reducing overlaps *increases* union (less double-counting), which would raise efficiency **if bbox were held fixed** — so the flat efficiency implies the policy avoided overlaps by **spreading pieces apart**, growing both union and bbox roughly in proportion and leaving the ratio unchanged. I did not decompose bbox vs union for the trained models (the models weren't saved), so this mechanism is the consistent explanation but not independently confirmed.
- **The C2 "collapse" finding is real but its interpretation was too strong.** The move-primitive *was* near-constant on the measured seed (fine-down, 880/880). But low move-primitive entropy ≠ "not learning": the same policy improved legality monotonically with budget, so it *is* learning — plausibly via piece selection or a coherent "separate the pieces" strategy — while using one dominant move type. C2 as written (primitive entropy) conflates "few move primitives" with "no learning" and mislabeled a learning policy as collapsed.

**A compounding root issue:** the reward the policy optimizes and the metric we grade on are *both* overlap-blind, in different directions. The cubed reward uses `space_utilization = sum-of-areas / bbox` (env `_cheap_metrics`), which ignores overlap and can be *inflated* by it; the success metric uses `union / bbox`, which is overlap-corrected but doesn't reward legality. Neither rewards *legal coverage*, so whatever legality the policy learned is credited by neither.

---

## Recommendation: yes — redefine the gate criteria before evaluating any redesign

The current gate would declare a redesign "inert" even when it substantially improves legality (as it just did). Before the sequential-placement redesign — or anything — is measured against this gate:

1. **Make the success metric legality-aware.** Options to choose among: score `packing_efficiency` only over **valid** layouts; use a legality-gated or combined metric (e.g. efficiency × validity, or efficiency with an overlap penalty); or promote `validity_rate` to a first-class, separately-reported gate criterion. Without this, the gate cannot detect the kind of learning that is actually happening.
2. **Fix the C2 collapse test.** Do not rely on move-primitive entropy alone. Better signals: does the policy's behavior/metrics **change with training** (learning-curve on the chosen metric), is piece-selection **state-dependent**, or does deterministic behavior differ from the untrained policy. Use "is it learning?" not "does it use many move types?"
3. **Align reward and metric on legal coverage.** Since the goal is legal packing, both the optimized reward and the graded metric should reward union-coverage *of valid layouts*. The current mismatch (reward = sum/bbox, metric = union/bbox, neither legality-aware) is why real progress went uncredited.

**Bottom line:** the R4 "fail" on efficiency is numerically correct, but the verdict "training is completely inert" is wrong — training demonstrably learned overlap avoidance (p = 0.013), and the gate's efficiency-only success metric is unable to detect it. The gate criteria (both the success metric and the C2 collapse test) should be redefined before any redesign is judged against them.
