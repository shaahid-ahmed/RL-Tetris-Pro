# PLAN_v2.md — Diagnosis of the M4 result + a redesigned autonomous search

> Supersedes the M4 section of PLAN.md; M1–M3, M5, M6 stand.

---

## Part A — Diagnosis (critical, not validating)

### A0. The result under review is a smoke test, not a research session

The pasted summary comes from `results/registry_smoke.jsonl`, which was generated to test the loop's *plumbing*. Its own `budget_config` proves it: `max_variants: 3`, `patience: 3`, `timesteps_per_variant: 8192`. That is not the designed session (20 variants, patience 6, 50k timesteps). Any reading of it as "the search did not beat the baseline" is a category error — it was never powered to answer that. This must be said first because the summary's own prose ("the search did not beat the manually-tuned baseline") overclaims.

### A1. Genuine negative result, or underpowered artifact? — **Underpowered artifact. Decisively.** Numbers:

- **Variants (3) < effective dimensionality of the search space.** `RewardConfig` has 8 fields, but on this env the effective count is far lower:
  - `overlap_penalty_weight`, `overlap_mode`, `invalid_penalty` are **inert** — the env reverts colliding moves, so overlaps never occur (validity 1.0, overlap_gap ≈ 7e-15 in every record).
  - `util_weight` is **inert as a standalone axis from the cubed incumbent**: cubed has one active term, so `util_weight` is a global positive scale on the reward, which PPO's advantage normalization cancels. **This is empirically confirmed:** v002 changed `util_weight` 1.0→0.8884 and produced *bit-identical* results to the baseline (mean 23.35964602579223, same 8-seed vector, same bbox 457353.61875).
  - That leaves ~4 axes that can actually change the objective: `util_exponent`, `dist_weight`, `bbox_shrink_weight`, `terminal_bonus`.
- **The 3 variants sampled only inert / negligible perturbations.** From the registry: v001 = `dist_weight` 0→−0.001879, v002 = `util_weight`→0.8884, v003 = `util_weight`→1.107. Two of three touched the inert `util_weight`. The one "live" axis touched (`dist_weight`) was set to −0.0019 — negligible against a utilization term of magnitude ~23³ ≈ 12,000, so it too was effectively a no-op (v001 and v003 returned identical per-seed vectors). **The three genuinely effective axes — `util_exponent`, `bbox_shrink_weight`, `terminal_bonus` — were never tried once.**
- **Patience (3) stopped at the floor.** 3 consecutive non-accepts = every variant. The session ended at the minimum number of steps that could possibly trigger it, before a single effective axis was characterized.
- **The training budgets were unequal.** Variants trained 8,192 steps; the baseline was measured at 50,000 (6.1×). Comparing a 6×-undertrained policy to the baseline is not evidence about reward quality; that two variants still landed within noise of the baseline on 1/6 the compute cuts *against* the "nothing helped" reading.

**Conclusion:** This run provides **zero** evidence about whether cubed is near-optimal. It is a null non-result produced by a search that was undirected (spent its budget on inert axes), undertrained (6× short), and terminated at the earliest possible point. It cannot distinguish "baseline is good" from "search never looked."

### A2. Win-threshold (`baseline + 2σ pooled`) — **statistically miscalibrated; biased toward rejection.**

- `compare()` (rltetris/evaluate.py:163) computes `pooled = sqrt(std_inc² + std_cand²)` where `std` is `np.std` over the 8 per-seed efficiencies — the **population standard deviation of the samples**, not the **standard error of the mean**. The quantity being compared is the *mean*, whose uncertainty is `SEM = std/√n = 0.986/√8 = 0.349`, not `0.986`.
- Effect: the gate demanded threshold 26.15 = baseline + 2×1.39, i.e. a **+2.79-point (+12%)** improvement. A defensible two-sample 95% test on 8+8 per-seed values (Welch, SE_diff ≈ 0.49, t≈2.14) needs only **≈ +1.05 points (+4.5%)**. The gate is **≈2.7× too strict** — the `√n` factor it forgot.
- With the search already undirected, this stacks a second bias toward "nothing works": even a real, modest improvement would be rejected.
- **Change it:** replace the σ-band with a two-sample test on the per-seed vectors (Welch's t at p<0.05) **plus a minimum practical effect size** (e.g. ≥ +0.5 absolute points) so we neither reject real gains nor chase noise. Revisit seed count if the coefficient of variation stays ~4%.

### A3. Single-instance evaluation — **a real, load-bearing limitation.**

Every number is from one instance (albano, 24 pieces). A reward that wins or loses on albano's specific geometry says little about general packing skill; the reward can silently overfit one instance's shape mix. Both positive and negative conclusions are instance-specific. `rltetris/datasets.py` already loads all 18 ESICUP instances, so multi-instance eval is cheap to add. Without it, confidence in any verdict is low: a candidate accepted on albano could regress elsewhere, and a candidate rejected on albano might win on average. Trustworthy acceptance requires ≥3–5 diverse instances with per-instance + aggregate reporting.

### A4. What I do **not** know (stated, not guessed)

- **Why v001 and v003 returned identical per-seed vectors** (and v002 matched baseline exactly). Hypothesis: perturbations too small/inert → PPO under seed=0 converged to the same policy. This is **not** verified; it's a hypothesis, not a finding.
- **Whether any policy had converged** at 50k (or 8k) steps — no learning-curve analysis exists. The absolute ~23% could be undertrained across the board; more steps might lift everyone and change rankings.
- **Training-seed variance.** Each config was trained with a single seed (seed=0). With n=1 training seed per config, the reward effect is confounded with training-seed noise; it cannot be separated from this data.
- **The reward landscape's shape** — only 3 inert points were sampled; nothing is known about the effective axes.
- **Whether 8 eval seeds adequately capture variance** (std/mean ≈ 4%; borderline).

### A5. Plain statement on adequacy

The executed run was a plumbing smoke test misread as a research result; it cannot answer the optimality question, and its summary overclaims by saying the search "did not beat" the baseline. Worse, the **designed** M4 (20 variants, undirected single-axis sampling, patience 6, single instance, single training seed, SEM-miscalibrated gate) would **also** fail to answer the question robustly: undirected sampling over a space with ~4 inert directions wastes most of the budget, the gate rejects real gains, and single-instance/single-seed results don't generalize. The design is inadequate for its stated purpose and needs the changes below before any optimality claim is made.

---

## Part B — PLAN_v2: redesigned autonomous search (revised M4)

**Context.** M1–M3, M5, M6 are sound and stay. The defect is concentrated in M4's *search design* and the acceptance statistic it depends on. PLAN_v2 replaces undirected single-axis sampling + a miscalibrated gate + single-instance/single-seed evaluation with: a corrected acceptance test, a pruned+rescaled effective search space, a structured then optimizer-driven proposal strategy, a budget scaled to dimensionality, and multi-instance validation before any acceptance. Milestones are ordered so each depends only on earlier ones.

### M4a — Fix the acceptance statistic and separate reward effect from seed noise
- Rewrite `compare()` to test the two per-seed efficiency vectors directly: **Welch's t-test (p<0.05)** on incumbent vs candidate, **AND** a minimum practical effect size (default ≥ +0.5 absolute points). Keep the validity non-regression gate. Preserve the `EvalResult` shape so M5/M6 are untouched.
- Add **training-seed replication**: each variant trains on ≥3 seeds; the metric aggregates per-seed *training* runs (not just eval seeds), so the reward effect is distinguishable from training-seed noise. (Compute cost noted in Open Questions.)
- Exit: a candidate identical to the incumbent is not "accepted"; a synthetic +1-point shift over the seed distribution *is* detected. Unit-tested like the existing win-gate tests.

### M4b — Prune inert dimensions; rescale the effective space
- Formally exclude the inert axes from proposals on this env: `overlap_penalty_weight`, `overlap_mode`, `invalid_penalty` (collision-free invariant) and `util_weight` **when it is the only active term** (registry-confirmed no-op). Document each with its evidence.
- Restrict proposals to the **effective axes** `{util_exponent, dist_weight, bbox_shrink_weight, terminal_bonus}`, and **rescale the magnitude bounds** so a perturbation is non-negligible against the ~12,000-scale utilization term — the v001 `dist_weight=−0.0019` was three-plus orders of magnitude too small to matter. Calibrate bounds so each axis, at its bounds, changes total reward by a meaningful fraction.
- Exit: a proposal on any effective axis measurably changes the trained policy (not bit-identical to parent).

### M4c — Structured screening, then optimizer-driven exploitation
- **Phase 1 (screening):** one-factor-at-a-time sweep — each effective axis at several magnitudes (e.g. 5 levels) from the incumbent — so **every axis is characterized before any convergence decision**. This is the direct fix for "the budget was spent on inert axes and the good ones were never tried."
- **Phase 2 (exploitation):** a black-box optimizer over the effective axes (CMA-ES or Bayesian optimization — see Open Questions on the dependency), seeded from the screening results, to search interactions the OFAT sweep can't. The proposer keeps writing hypotheses, but selection is now driven by prior results, not undirected sampling.
- Exit: the registry shows every effective axis screened at multiple magnitudes, then optimizer-selected proposals.

### M4d — Budget scaled to dimensionality; stopping rule that can't quit early
- Budget sized to the space: screening ≈ (#axes × #levels) evaluations (≈4×5 = 20) **plus** exploitation (≈30–50 optimizer evals) → target **~50–80 variants**, not 20.
- Replace patience-on-consecutive-rejects with: **never stop during screening** (all axes must be characterized); in exploitation, stop only on **optimizer convergence** (no improvement over a full optimizer window) or a hard budget ceiling.
- **Equal, convergence-checked training budget** for variants and baseline (same timesteps; both verified past the learning-curve knee — a short learning-curve study may be needed first; see Open Questions).
- Exit: no session can terminate before every effective axis has been screened.

### M4e — Multi-instance validation before acceptance
- Freeze baselines on **≥3–5 diverse ESICUP instances** (varying piece count / irregularity) via the existing `rltetris/datasets.load_instance` — no new loader needed.
- A candidate is accepted only if it passes the M4a test on the primary instance **and** does not significantly regress on the others (or wins on a pre-registered aggregate). Report per-instance + aggregate in the M6 rollup.
- Exit: no acceptance rests on a single instance.

### M4f — Re-run, then re-diagnose
- Run one full session under the new design; regenerate the rollup; explicitly re-answer "is cubed near-optimal on this env?" with adequate evidence, and report optimizer convergence and per-axis sensitivity (which axes, if any, actually moved efficiency).
- Exit: a verdict backed by a search that was powered to reach it.

### Verification (per milestone)
- M4a/M4b: unit tests (Welch gate behavior; proposal-changes-policy) mirroring existing `tests/test_m2_evaluate.py`, `tests/test_m4_propose.py`.
- M4c/M4d: a stubbed loop test asserting all axes are screened before any stop, and that stopping follows optimizer/budget, not reject-count (extends `tests/test_m4_loop.py`).
- M4e: a multi-instance eval test on 2 small instances.
- M4f: a real bounded run + rollup, reviewed like the M4 smoke run was.

---

## Resolved decisions (from review)

1. **Enrich the env — via penalized overlaps.** Stop reverting colliding moves; pieces may overlap but overlap is penalized. This makes `overlap_penalty_weight` / `overlap_mode` / `invalid_penalty` **live** axes, makes `packing_efficiency` (union / bbox) genuinely diverge from `space_utilization` (sum-of-areas / bbox), and revives the honest-vs-gameable metric tension and the M5 gaming detector. Keeps the bounding-box objective. This becomes the **foundational milestone M4-enrich**, before M4a. (Strip-packing deferred as a possible later objective-migration.)
2. **Optimizer dependency:** approved if needed. Plan: CMA-ES (`cma` or `nevergrad`) for M4c Phase 2, introduced only if screening warrants it.
3. **Compute: CPU parallelism, not GPU.** Benchmarked on this machine (Apple Silicon, 10 cores = 4 perf + 6 eff): MPS/Metal is available but **~36% slower than CPU** for this small 64×64 CNN (170 vs 266 steps/s) — transfer overhead dominates. The lever is running **3–4 variants concurrently** across the performance cores (~3–4× throughput), plus modest replication (3 training seeds, 3 instances). Metal is not used.
4. **Training-seed replication:** 3 seeds (revisit if per-config training variance stays high).
5. **Convergence check:** a short learning-curve study (efficiency vs timesteps for cubed) runs as **M4-enrich.1**, before the search, since the enriched env changes the training dynamics anyway.

## Revised milestone order (post-decision)

`M4-enrich` (penalized-overlap env + learning-curve check) → `M4a` (Welch+effect-size gate, training-seed replication) → `M4b` (effective axes + rescaled bounds, now ~6–7 live axes) → `M4c` (OFAT screening → optimizer) → `M4d` (parallel, dimensionality-scaled budget, no early stop before screening) → `M4e` (multi-instance) → `M4f` (re-run + re-diagnose).
