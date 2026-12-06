# SPEC_baseline.md — Classical NFP + Bottom-Left-Fill nesting baseline

> Spec only, **no code**. Per `RESEARCH.md` Area 4 + recommendation: build the classical NFP + bottom-left-fill (BLF) solver as the **mandatory non-learned baseline** before any further RL work, and close the objective-comparability gap as part of *this* milestone. Every decision below is stated and justified explicitly. Unverifiable claims are marked **[unverified]**.
>
> **Review gate:** implementation begins only after this spec is approved. Scope excludes any metaheuristic (SA/GA) on top of BLF, and excludes any change to the RL path (`rltetris/env.py`, `reward.py`, `train.py`, or anything they import).

## Confirmed instance facts (read from `data/albano/albano.xml` via `rltetris.datasets`)

- Board / strip: **29000 (x) × 4900 (y)**. Interpreted as a **strip of fixed width H = 4900** (the y dimension) extending in **x** (length, bounded by 29000). A perfect pack would use length 42,656,785 / 4900 ≈ **8705**.
- Pieces: **8 distinct, 24 total** (quantities 2,2,4,4,4,4,2,2). Vertex counts 4–14.
- **Total piece area (all 24 copies, real units): 42,656,785.**
- **5 of the 8 distinct pieces are concave** (pieces 0,3,4,6,7). This is decisive for the NFP method: convex-only Minkowski is insufficient.
- Every piece allows orientations **[0°, 180°]** in the XML.
- Published best-known Albano packing: literature suggests utilization in the high-80s % **[unverified — exact best-known value not confirmable from retrieved sources; check ESICUP before quoting]**.

---

## Decision 1 — NFP computation: **implement via Minkowski sum on Shapely primitives** (not a library)

**Choice.** Compute NFP(A, B) in-repo as the **Minkowski sum A ⊕ (−B)** using Shapely, handling concavity by **triangulating each polygon into convex parts, summing convex-pair by convex-pair, and unioning**.

**Why not an existing library.** I checked (WebSearch, this session):
- **pynest2d** (Ultimaker, actively maintained, v4.12.0) — bindings to `libnest2d`, but it is a **full nesting engine** (its own placement + optimizer), not an NFP primitive. Using it would *replace* the BLF solver this milestone is meant to build and control, defeats the "inspectable classical baseline" purpose, optimizes its own objective (conflicting with Decision 5), and is a **fragile C++/Protobuf build** (Cura ships it prebuilt; pip installs are unreliable).
- **nest2D** (PyPI) — same underlying lib, **AGPL-licensed** → avoid.
- **Shapely** (already a repo dependency, v2.1.2) — confirmed **no Minkowski primitive** (`dir(shapely)` has none), but it provides `ops.triangulate`, affine transforms, and `unary_union` — enough to build a correct NFP with **zero new dependencies** and full control.

**Method (to implement).**
- NFP of stationary A and orbiting B (reference point = B's translation) is the Minkowski sum `A ⊕ (−B)`, where `−B` is B reflected through the origin (`shapely.affinity.scale(B, -1, -1, origin=(0,0))`).
- Minkowski sum of two **convex** polygons = convex hull of the pairwise vertex sums (`{a+b}`), which Shapely computes via `MultiPoint(...).convex_hull`.
- For **concave** A and/or B: triangulate each with `shapely.ops.triangulate`, **filter to triangles whose representative point lies inside the source polygon** (Delaunay triangulates the convex hull, so exterior triangles must be dropped), Minkowski-sum every (triA, triB) convex pair, then `unary_union` all results. This yields the exact NFP for concave polygons.
- Complexity is O(#triA × #triB) per pair; with ≤14 vertices/piece and 24 pieces this is trivially small. NFPs between distinct piece types are **cached** (only 8 distinct shapes).

**Robustness note.** Shapely `buffer(0)` / `make_valid` is applied to clean any sliver artifacts from the union. Degenerate touching (measure-zero contact) counts as **feasible** (touching, not overlapping), matching NFP-boundary semantics.

---

## Decision 2 — Piece ordering: **decreasing area, ties broken deterministically**

**Choice.** Sort all 24 physical pieces by **descending polygon area**; break ties by (piece_id, copy_index) so the order is fully reproducible.

**Why.** Placing the largest pieces first is the standard BLF convention (Burke, Hellier, Kendall & Whitwell 2006): large pieces have the fewest legal positions late in construction, so committing them first avoids being unable to place them into the fragmented gaps left behind. Decreasing-area is the most common and best-documented single rule; more elaborate orderings (and searching over order) are explicitly a **later metaheuristic follow-up**, out of scope here.

---

## Decision 3 — Placement rule: **left-bottom-most position feasible against ALL placed pieces jointly**

**Choice.** For each piece in sequence, its reference point (its own bbox-min corner, so the piece's local origin sits at (0,0)) is placed at the feasible position that **minimizes x, then minimizes y** (left first — because x is the strip's open/length axis we want to shorten — then bottom).

**Feasible region (computed jointly, not just vs the most recent piece).**
- **Inner-fit region (IFP):** translations keeping the whole piece inside the strip `y ∈ [0, H]`, `x ∈ [0, L_max]` (L_max = board length 29000, used only to keep the region a finite polygon). For an axis-aligned strip this is the rectangle `x ∈ [0, L_max − w]`, `y ∈ [0, H − h]` (w,h = piece bbox size).
- **Forbidden region:** the **union of the interiors of NFP(P_k, piece)** translated to each already-placed piece P_k's reference, over **all** k. Using the union of all placed pieces' NFPs is what makes placement jointly collision-free, per the requirement.
- **Feasible region** = `IFP.difference(unary_union(all NFP interiors))` — a (multi)polygon; NFP boundaries are feasible (touching allowed).

**Selecting the position.** By the NFP property the optimal left-bottom placement is a **vertex of the feasible region**. Implementation enumerates the feasible region's boundary coordinates and picks the vertex with lexicographically minimal **(x, y)**.

**Tie-breaking (specified).** If multiple feasible vertices share the same minimal x, take the one with minimal y. If still exactly tied (coincident points from different boundary sources), pick deterministically by the order they appear in the region's exterior-then-interior ring traversal. **No randomness** is used anywhere → identical output on repeated runs (confirmed empirically in the report).

**Infeasibility handling.** If a piece has no feasible position within `[0, L_max]` (should not occur given the board length), the run records a placement failure for that piece rather than overlapping it — legality is never violated to force a placement.

---

## Decision 4 — Rotation: **fixed orientation (0° only) in v1**

**Choice.** v1 places every piece at **0°**, no rotation, no 180° flip — even though the XML permits [0°, 180°].

**Why.** It is the cleanest, fully-deterministic lower bound: it isolates the quality of the BLF construction itself without multiplying NFP computations or introducing an orientation search. It establishes an honest floor that is already expected to dominate the RL numbers by a wide margin (the point of this milestone).

**What it costs.** The canonical Albano results allow 0°/180° (and the best OR results use rotations), so fixed-orientation BLF leaves packing quality on the table — typically **a few percentage points of utilization [unverified — exact magnitude for Albano not confirmed]**. Adding the 0°/180° choice per piece (place the better of the two) is the **first follow-up** after v1, and is cheap (2× NFPs per piece, all cacheable).

---

## Decision 5 — Objective-comparability fix: one canonical utilization metric, reported alongside the existing one

**The gap.** This project's RL metric is `packing_efficiency = union_area / bbox_area × 100` (`env.honest_metrics`), computed on the **scaled 800×800 canvas** with a random-init, free-floating layout. Published Albano results are **strip-packing utilization** on the real geometry. These produced non-comparable numbers (RL ≈ 18%; classical ≈ high-80s%).

**Canonical metric (used for every result from here on, in addition to the existing metric).**

> **U_canonical = (total piece area) / (bounding-box area of the final packed layout) × 100**, computed on the **actual Albano geometry in native XML units** (not the rescaled canvas).

**Precise definitions and why two numbers are still reported:**
1. **U_canonical** (new, primary): `42,656,785 / [(max_x−min_x)(max_y−min_y)] × 100` on the real packed layout.
2. **Existing `union/bbox`** (`env.honest_metrics`-style), reported for continuity with the RL history. **Note — these two coincide for any valid (collision-free) layout:** with no overlap, `union_area == total piece area`, so `union/bbox == U_canonical`. The classical solver always produces collision-free layouts, so both numbers will be equal for it; they are reported together precisely to make that identity explicit and to keep the classical result on the *same axis* as the RL/do-nothing numbers.
   - **Scale-invariance note:** `area/bbox` is a ratio, invariant under the uniform 0.05 scaling, so the metric mismatch was never about scale — it was about **objective/container** (compacted strip vs random-init free canvas). U_canonical removes the ambiguity by fixing geometry + definition.
3. **U_strip** (secondary, for published comparability only): `total piece area / (strip_width H × used_length) × 100`, with H = 4900 and used_length = layout x-extent. This is the number comparable to the literature's Albano utilization (best-known **[unverified]**). Reported but **not** the canonical project metric, because it depends on the strip-width convention.

All three will be reported for the baseline; **U_canonical is the single number to use going forward** for cross-method comparison, and the existing `union/bbox` continues to be reported so historical RL numbers stay comparable to their own lineage.

---

## Decision 6 — Unverifiable claims are marked, not estimated

Carried through this spec and into the report:
- Exact **published best-known Albano utilization** → **[unverified]** (high-80s% suggested by literature; confirm via ESICUP).
- Exact **utilization cost of excluding rotation** → **[unverified]**.
No placeholder numbers are substituted for these.

---

## Planned module & report (for the post-approval implementation phase)

**Module (standalone, RL path untouched):**
- New file(s) under e.g. `rltetris/nfp.py` (NFP via Minkowski) + `rltetris/blf.py` (ordering, placement loop, metrics), driven by a `scripts/run_blf_baseline.py`. These **import only** `rltetris.datasets`/`shapely`; they do **not** import or modify `env.py`, `reward.py`, `train.py`, `evaluate.py`, or the loop.
- Reuses the already-parsed real Albano instance from `rltetris.datasets.load_instance("albano")`.

**Report to produce (then stop for review):**
- Final utilization under **both** definitions: existing `union/bbox` **and** U_canonical (they will match for the valid layout), plus U_strip for published comparability.
- A comparison table against the three existing project numbers, on the shared `union/bbox` axis:

  | method | valid | union/bbox (project metric) | U_canonical | notes |
  |---|---|---|---|---|
  | random | 0/24 | 17.08 | n/a (invalid) | `r4_gate_corrected.json` |
  | best RL policy (100k) | 19/24 | 18.18 | — | `r4_gate_corrected.json` |
  | do-nothing | 24/24 | 18.87 | — | `results/do_nothing_baseline.json` |
  | **classical NFP+BLF** | **—/24** | **(to measure)** | **(to measure)** | this milestone |

- **Wall-clock time** to solve the 24-piece instance.
- **Determinism statement:** v1 has **no stochastic element** (deterministic ordering + deterministic tie-break, no RNG); the report will confirm identical output across two runs, and flag any incidental nondeterminism (e.g. Shapely coordinate ordering) if observed.

## Explicitly out of scope for this milestone
- No simulated annealing / GA / any metaheuristic over piece order or orientation (possible follow-up).
- No rotation in v1 (0°/180° is the first follow-up).
- No change to any RL code or the RL evaluation pipeline.
- No commit.
