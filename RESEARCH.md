# RESEARCH.md — Adjacent-field approaches mapped to this project's diagnosed failure modes

> Time-boxed comparison (target read: 15–20 min). Purpose: connect established work in four adjacent areas **directly** to the three failure modes already diagnosed here, and make a call on which approach(es) to pursue. Not a survey.
>
> **The three failure modes this document is measured against** (from `LEARNABILITY_DIAGNOSIS.md`, `R4_GATE_RESULT.md`, `R4_GATE_CORRECTED_RESULT.md`, `GENERALIZATION_PROBE_RESULT.md`):
> - **F1 — Sparse action *effect*.** 93% of single-piece nudges changed neither bbox nor utilization at all → near-flat action-advantage → constant-action collapse. (Note: this is *effect* sparsity, stronger than reward sparsity — most actions are literal no-ops on the objective.)
> - **F2 — Trivial do-nothing optimum.** Every episode starts already collision-free, so the honest floor is *inaction* (24/24 valid, 18.87 eff), which strictly beats the trained policy (19/24, 18.18).
> - **F3 — Legality-blind metric.** Efficiency was `union/bbox` scored on *any* layout, valid or not; overlap avoidance was invisible to the success signal.
>
> **Verification note.** Every source below was checked against a real paper/system this session. Where a specific quantitative claim (e.g. current best-known packing for Albano) could not be confirmed from the retrieved sources, it is flagged **[unverified]** rather than filled in.

---

## Area 1 — Chip placement / VLSI floorplanning via RL

**Sources.** Mirhoseini, Goldie et al., *A graph placement methodology for fast chip design*, **Nature 594 (2021)** ([PubMed](https://pubmed.ncbi.nlm.nih.gov/34108699/), [Google blog](https://research.google/blog/chip-design-with-deep-reinforcement-learning/), open-source [circuit_training](https://github.com/google-research/circuit_training)); rebuttal: Cheng, Kahng et al., *The False Dawn: Reevaluating Google's RL for Chip Macro Placement*, [arXiv:2306.09633](https://arxiv.org/abs/2306.09633) (also [CACM](https://cacm.acm.org/research/reevaluating-googles-reinforcement-learning-for-ic-macro-placement/)).

| Field | Detail |
|---|---|
| **State / observation** | Edge-based **graph convolutional net** embedding of the netlist (macros, connectivity) + a coarse grid representation of the canvas with already-placed macros + current-macro/metadata features. Explicitly a learned graph embedding, not a raster. |
| **Action space** | **Discrete, sequential construction.** One macro placed per step onto a cell of a coarse grid; infeasible cells (density/overlap) are **masked** out. After all macros are placed, standard cells are placed by a classical force-directed method (not RL). |
| **Credit assignment / sparsity** | Reward is **terminal/sparse**: ~0 until the final macro, then a single negated proxy cost (approx. wirelength + congestion + density). Made learnable by (a) construction — every action places a real object and permanently changes the canvas — and (b) a value network + heavy pretraining across many chips for transferable representations. |
| **Documented failure modes / fixes** | The flagship result is **contested**: *The False Dawn* reports that a classical **Simulated Annealing** baseline matches or beats the RL agent, that reproducibility was undermined by withheld steps, and that RL did not place in the top-5 of a 2023 open contest ([arXiv:2306.09633](https://arxiv.org/abs/2306.09633)). This is itself a documented lesson, see the recommendation. |
| **Maps to our failures** | Strongest **structural** analog (2D canvas, sequential discrete placement against a global spatial objective): construction directly kills **F1**, masking addresses **F3**, and an empty canvas kills **F2** — but its own controversy is a direct warning that RL here may not beat a classical baseline. |

---

## Area 2 — Neural combinatorial optimization (construction-based RL)

**Sources.** Vinyals et al., *Pointer Networks*, NeurIPS 2015; Bello et al., *Neural Combinatorial Optimization with RL*, [arXiv:1611.09940](https://arxiv.org/abs/1611.09940) (2016); Kool, van Hoof, Welling, *Attention, Learn to Solve Routing Problems!*, **ICLR 2019**, [arXiv:1803.08475](https://arxiv.org/abs/1803.08475) + [code](https://github.com/wouterkool/attention-learn-to-route).

| Field | Detail |
|---|---|
| **State / observation** | Set embedding of problem elements (city/customer coordinates) via attention/pointer encoder; decoder state = partial tour + current node + a **mask** of already-visited nodes. Low-dimensional geometric input, not pixels. |
| **Action space** | **Discrete, sequential construction.** One element appended to the partial solution per step (pick the next city); visited elements masked → every action is feasible and consequential. |
| **Credit assignment / sparsity** | Reward is **purely terminal** (negative tour length, revealed only at the end). Handled *not* by per-step shaping but by **REINFORCE with a strong baseline**: a critic (Bello 2016) or a **greedy-rollout baseline** (Kool 2019), later multi-rollout baselines (POMO, Kwon 2020). The baseline-reduced return attributes a single end-of-episode signal across all construction steps. |
| **Documented failure modes / fixes** | Value-function baselines were found high-variance/unstable for this setting; **Kool 2019's greedy-rollout baseline explicitly replaced the critic** and improved training. Pure pointer-nets also struggle to encode hard geometric constraints beyond "already used." |
| **Maps to our failures** | This is the **credit-assignment recipe** for exactly our sparse-signal problem: construction removes no-op actions (**F1**), masking enforces feasibility (**F3**) — but plain TSP/VRP framing does not model 2D overlap geometry, so borrow the *training method*, not the *problem*. Does not by itself address **F2** (that's a task-setup property). |

---

## Area 3 — Robotic / warehouse bin-packing via RL (closest applied domain)

**Sources.** Zhao, She, Zhu, Yang, Xu, *Online 3D Bin Packing with Constrained Deep RL*, **AAAI 2021**, [arXiv:2006.14978](https://arxiv.org/abs/2006.14978) / [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/16155); *GOPT: Generalizable Online 3D BPP via Transformer* (2024), [arXiv:2409.05344](https://arxiv.org/pdf/2409.05344); *Robotic Palletization via Iterative Action Masking Learning* (2024), [arXiv:2404.04772](https://arxiv.org/pdf/2404.04772).

| Field | Detail |
|---|---|
| **State / observation** | A **height-map** of the bin (top-down occupancy grid) + dimensions of the current/next item(s). Geometric, low-dimensional, and it *does* encode what will be acted on (the incoming item). |
| **Action space** | **Discrete placement.** Choose a placement position (and orientation) for the current item on the bin grid. Zhao 2021's core device: **predict a feasibility mask** for placements as an auxiliary task, then **project** the actor's action probabilities onto feasible placements — legality is enforced, not merely penalized. |
| **Credit assignment / sparsity** | Framed as a **constrained MDP**, actor-critic. Because an item **must be placed every step** and each placement changes the height-map, per-step effect is guaranteed; reward (e.g. space utilization / number packed) is dense enough that advantage estimates are informative. |
| **Documented failure modes / fixes** | The central engineered problem is *feasibility* (stability + no-overlap + order constraints). The fix is exactly the masking/projection scheme above; palletization follow-ups iterate the mask learning. Infeasible-action collapse is pre-empted by construction. |
| **Maps to our failures** | **Directly addresses all three.** Online arrival = start from an **empty bin** (kills **F2**, there is no do-nothing — an item is always pending); every action **places** an item (kills **F1**); the **feasibility mask** makes legality first-class (kills **F3**). This is the closest existing template to a correctly-posed version of our task. |

---

## Area 4 — Classical OR nesting heuristics for irregular 2D packing (non-learned baseline)

**Sources.** **Albano & Sapuppo (1980)**, *Optimal allocation of two-dimensional irregular shapes using heuristic search methods*, IEEE Trans. SMC — **the origin of this project's `albano` instance** (textile industry, 24 items; bottom-left placement guided by tree search). Burke, Hellier, Kendall, Whitwell (2006), *A new bottom-left-fill heuristic for 2D irregular packing*, Operations Research. Gomes & Oliveira (2006), *Solving irregular strip packing by hybridising simulated annealing and linear programming*, **EJOR 171(3):811–829** ([ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0377221704005879)). Review: *Two-dimensional irregular packing problems: a review*, [Frontiers 2022](https://www.frontiersin.org/journals/mechanical-engineering/articles/10.3389/fmech.2022.966691/full).

| Field | Detail |
|---|---|
| **State / representation** | Exact polygon geometry. The key primitive is the **No-Fit Polygon (NFP)**: for a pair of pieces, the locus of positions where they touch but do not overlap — collision detection becomes point-in-polygon, and *legal* placements are exactly the NFP boundary/exterior. |
| **"Action" (construction step)** | Place the next piece at a legal position, typically **bottom-left** among NFP-feasible spots (BLF). Metaheuristics (GA, SA) search over **piece order + rotation**; e.g. Gomes & Oliveira use SA over sequence with **LP-based compaction/separation** to locally optimize placements. |
| **Legality / objective** | Legality is **structural** (NFP makes overlap impossible), never a soft penalty. Objective is true strip-packing **utilization**. |
| **Documented performance** | These methods are the state of practice on the ESICUP suite incl. Albano; Gomes & Oliveira (2006) reported improving best-known results at the time. The Albano instance is **near-saturated** — the literature describes ~a decade of research yielding only single-digit-% utilization gains. **[unverified: exact current best-known utilization for Albano]** — not confirmable from retrieved sources; check ESICUP directly before quoting a number. |
| **Maps to our failures** | It doesn't "map to" the failures — it **doesn't have them**: NFP = legality by construction (anti-**F3**), sequential placement = every step has effect (anti-**F1**), empty start = no do-nothing (anti-**F2**). It is the honest non-learned baseline this project currently lacks. |

**Objective-comparability caveat (important):** this project evaluates **bbox-area on a scaled canvas**, not ESICUP strip-packing utilization (documented in `rltetris/datasets.py`). Its ~18% "efficiency" numbers are therefore **not comparable** to published Albano results (which are high, in the ~80s% range **[exact value unverified]**). Any classical-vs-RL comparison must first put both on the same objective.

---

## Recommendation (a call, not a menu)

### First, the uncomfortable but honest conclusion
**If the goal is "produce good packings of Albano," this is a solved classical-OR problem and RL is not needed.** The instance literally originates as a 1980 OR benchmark (Albano & Sapuppo), and NFP + bottom-left / SA-LP hybrids (Burke 2006; Gomes & Oliveira 2006) reach near-optimal utilization on it. A from-scratch RL agent — which this project has spent six diagnostic rounds failing to make *beat inaction* — will not beat those. The `GENERALIZATION_PROBE_RESULT.md` finding (trained policy is worse than do-nothing) is what "using RL where OR already wins" looks like. **Action: build the classical NFP+BLF (and ideally an SA-over-sequence) solver as the mandatory baseline. If good Albano packings are the actual deliverable, that baseline is the answer — stop here.**

### If the goal is specifically a *learnable* RL substrate (the project's stated framing)
Then the call is: **adopt the robotic online-BPP formulation (Area 3) as the template, powered by the neural-CO credit-assignment recipe (Area 2), benchmarked against the classical baseline (Area 4).** Rationale — it is the only one of the four that structurally removes **all three** diagnosed failures at once:

- **Reformulate as construction from an empty sheet** (place one piece per step). This is the single highest-leverage change: it kills **F1** (every action places a piece → guaranteed effect, no more 93% no-ops) *and* **F2** (nothing is placed at the start → inaction is not a valid solution, let alone the optimum). This is what Areas 1, 2, and 3 all share and what the current incremental-nudge MDP fundamentally lacks.
- **Enforce legality by masking / NFP-feasible action sets** (Zhao 2021's feasibility mask; Area 4's NFP). Legality becomes a constraint on the action space, not a term the metric can ignore — kills **F3** at the source, deeper than the legality-aware *metric* patch already applied.
- **Use a terminal/dense placement reward with a strong baseline** (Kool 2019 greedy-rollout, or a per-placement incremental-coverage reward). Construction makes even a terminal reward learnable; a per-placement Δ-coverage reward makes it dense. Either works *because* the effect-sparsity is gone.

### What is NOT worth pursuing (stated plainly)
- **Any further patching of the incremental single-piece-nudge MDP.** Confirmed dead (`R4_GATE_RESULT.md` §diagnosis; do-nothing beats it). This research does not revive it.
- **Pure pointer-network / TSP framing as-is (Area 2 as a problem).** It has the right *training machinery* but does not model 2D overlap geometry; take the baseline/masking recipe, not the problem definition.
- **Chasing an RL "win" on Albano as an end in itself.** Area 1's *The False Dawn* is the cautionary tale: even a flagship RL-for-placement result was matched/beaten by classical SA. RL here is only defensible as a research vehicle for **learned, transferable, or scale-generalizing** packing — and it must be evaluated against the NFP/SA baseline, never again against a random or do-nothing floor.

### One-line verdict
Build the classical NFP baseline first (it may be the whole answer); if pursuing RL, copy the **online-BPP construction + feasibility-mask** template, not the nudge MDP — and hold it to the classical baseline, on a shared objective.

---

## Sources
- Chip placement: [Nature 2021 (PubMed)](https://pubmed.ncbi.nlm.nih.gov/34108699/) · [Google blog](https://research.google/blog/chip-design-with-deep-reinforcement-learning/) · [circuit_training](https://github.com/google-research/circuit_training) · [The False Dawn, arXiv:2306.09633](https://arxiv.org/abs/2306.09633) · [CACM](https://cacm.acm.org/research/reevaluating-googles-reinforcement-learning-for-ic-macro-placement/)
- Neural CO: [Bello 2016, arXiv:1611.09940](https://arxiv.org/abs/1611.09940) · [Kool 2019, arXiv:1803.08475](https://arxiv.org/abs/1803.08475) · [code](https://github.com/wouterkool/attention-learn-to-route)
- Robotic BPP: [Zhao 2021, arXiv:2006.14978](https://arxiv.org/abs/2006.14978) · [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/16155) · [GOPT 2024, arXiv:2409.05344](https://arxiv.org/pdf/2409.05344) · [Palletization masking 2024, arXiv:2404.04772](https://arxiv.org/pdf/2404.04772)
- Classical OR: [Gomes & Oliveira 2006, EJOR](https://www.sciencedirect.com/science/article/abs/pii/S0377221704005879) · [2D irregular packing review, Frontiers 2022](https://www.frontiersin.org/journals/mechanical-engineering/articles/10.3389/fmech.2022.966691/full) · Albano & Sapuppo 1980, IEEE Trans. SMC (origin of the `albano` instance; cited via the review literature above) · Burke et al. 2006, Operations Research
