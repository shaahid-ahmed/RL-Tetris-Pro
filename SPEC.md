# SPEC.md — RL-Tetris-Pro: Current State Description

This document is a faithful description of what exists in the repository **as of commit `1d958c7`** (branch `main`). It does not propose changes. The repository contains exactly six files: `README.md`, `LICENSE`, `requirements.txt`, `gym_env.py`, `model.py`, and `model_ppo.py`. There is no dataset directory, no test directory, no config files, no notebooks, and no CI configuration.

---

## 1. Architecture

### 1.1 Module Inventory

| File | Role | Wired into pipeline? |
|---|---|---|
| `gym_env.py` | Custom Gymnasium environment (`MovingPolygonsEnv`) + a standalone training script using **A2C** | Yes — self-contained, runs on import |
| `model_ppo.py` | A second, near-duplicate copy of `MovingPolygonsEnv` + a standalone training script using **PPO** | Yes — self-contained, runs on import |
| `model.py` | PyTorch `Actor`/`Critic` network definitions (DDPG-style architecture) | **No** — not imported or referenced by `gym_env.py` or `model_ppo.py`; dead/orphaned code |
| `README.md` | Project description | N/A (documentation only) |
| `requirements.txt` | Unpinned dependency list | N/A |

There is no separate module for: the reward function, the training loop, evaluation/benchmarking, or a baseline heuristic comparison. Each of these concerns is inlined directly into either `gym_env.py` or `model_ppo.py`, and each file duplicates its own full copy of the environment rather than importing a shared one — **the two environments are independently maintained forks of each other, not a single canonical environment.**

### 1.2 Environment: `MovingPolygonsEnv` (defined twice, once per file)

Both copies subclass `gymnasium.Env` and model the task as: given a fixed, hardcoded set of 22 polygons (rectangles and irregular concave/convex shapes with hand-typed vertex coordinates and RGB colors baked directly into `_create_polygons()`), select one polygon at a time (round-robin via `self.selected_polygon_index`) and apply a discrete transform to it, with the goal of packing all polygons into as small a bounding box as possible without overlap.

**Observation space:** `Box(low=0, high=255, shape=(64, 64, 3), dtype=uint8)` — a downsampled RGB raster image. The observation is produced by `_get_observation()`, which draws all polygons onto an off-screen `pygame.Surface((64, 64))` (via `pygame.draw.polygon`) and converts it to a NumPy array with `pygame.surfarray.array3d` + `np.rot90`/`np.flipud`. **The agent only ever sees rendered pixels** — there is no vector/geometric state representation (positions, sizes, or overlap flags) passed to the policy directly.

**Action space:** `Discrete(7)`. Action `0` is an implicit no-op (no branch handles it in `step()`); actions `1`–`6` map to:
1. Move selected polygon left
2. Move selected polygon right
3. Move selected polygon up
4. Move selected polygon down
5. Rotate clockwise
6. Rotate counter-clockwise

Movement/rotation amount is controlled by `Polygon.speed` (`5` in `gym_env.py`, `50` in `model_ppo.py` — the two copies disagree on this constant).

**Polygon class:** Holds raw `points`, a scaled copy `scaled_points` (scaled by `0.05`), a `color`, a `speed`, bounding `width`/`height` (and their scaled equivalents), current `x`/`y` offset, and a `selected` flag. `move()` applies the requested translation/rotation, then re-checks for collisions and reverts the move if a collision resulted (implemented differently in each file — see §4).

**Reset:** `_create_polygons()` rebuilds the same hardcoded 22-polygon list every episode (a commented-out block shows an alternate path that would generate random polygons, but it is disabled). Initial placement is either fully random (`initialize_random_positions`, rejecting placements that collide) or, in `gym_env.py` only, seeded from an externally supplied list of positions (`initialize_best_positions`, used by the outer while-loop — see §1.3).

**Collision detection:** `overlap()` builds `shapely.geometry.Polygon` objects for each shape (offset by their current `x`/`y`) and uses `.intersects()`. `check_all_collisions()` iterates over all pairs (`gym_env.py`) or over the currently selected polygon against all others (`model_ppo.py`).

**Rendering:** `render()` in `gym_env.py` is fully commented out (a no-op stub); in `model_ppo.py` it actively opens a `pygame.display` window and blits every polygon plus a score readout each call. `model_ppo.py`'s `__init__` also unconditionally calls `pygame.display.set_mode(...)`, i.e. it requires a real (or virtual) display to even construct the environment.

**Dead code inside the environment:** A `recpack()` method exists in `gym_env.py` that wraps `rectpack.newPacker` to compute a rectangle-packing layout for the polygons' bounding boxes and assign it back to `polygon.x/y`. It is **never called** anywhere in either script — `rectpack` is imported and a packer-based positioning routine exists, but no baseline packing is ever produced or measured with it.

### 1.3 Training Script: `gym_env.py` (bottom of file, module-level code — runs on import)

- Creates directories `models/A2C` and `logs`.
- Hardcodes an initial position list `v` (23 `(x, y)` tuples) used to seed the very first episode via `initialize_best_positions`.
- Wraps the env in SB3's `Monitor`, then `DummyVecEnv`.
- Enters a `while c == 0:` loop that alternates between two nearly identical branches (`a == 0` vs `a != 0`), each of which:
  - Instantiates a **fresh `A2C("CnnPolicy", ...)`** model every iteration (`learning_rate=0.0001`, `device='cuda'`, `tensorboard_log=logdir`).
  - Calls `model.learn(total_timesteps=3000, reset_num_timesteps=False, tb_log_name="A2C")`.
  - Runs an inner loop of `num_episodes = 3000`, each iteration doing exactly **one** `env.reset()` + **one** `model.predict()`/`env.step()` call (not a full rollout to `done`), tracking the best `info['ratio']` seen.
  - Feeds the best-found polygon positions (`points[0]['pos']`) back into `v`, which reseeds the *next* environment instance's initial layout — i.e., this loop is an outer iterative-improvement wrapper around repeated short A2C training bursts, using the previous best layout as the next starting point.
  - Increments/decrements a counter `a` and checks a termination flag `ps >= best_score`.
- `ps` is initialized to `-inf` and **is never reassigned anywhere in the file**, so `ps >= best_score` is always `False` and `c` is never incremented — **the outer `while c == 0` loop never terminates on its own** (see §4, Gaps).
- The trained model is never saved (`model.save(...)` is commented out).
- No `EvalCallback` or `RewardLogging` callback is actually used, despite both being imported/defined (the `RewardLogging` class is entirely commented out).

### 1.4 Training Script: `model_ppo.py` (bottom of file, module-level code — runs on import)

- Wraps the env in `DummyVecEnv` only (no `Monitor`).
- Creates a single `PPO("CnnPolicy", env, verbose=1)` with default hyperparameters (none overridden).
- Runs `num_episodes = 3`. For each episode, loops `while not done`, calling `model.predict()`/`env.step()` up to `episode_steps < 20000` total steps (a global cap shared across all episodes, not reset per episode), then calls `model.learn(total_timesteps=episode_steps)` **once at the end of each episode** using the cumulative step count.
- Tracks `best_score`/`best_observation` based on the final-step `reward` of each episode (the cubed utilization score — see §2).
- Calls `model.save("ppo_polygon_packing")` at the end (this save call is *not* commented out, unlike the A2C script).
- Prints `points`, `best_score`, and a `best_ratio` variable that is **initialized to `-inf` and never updated**, so the final printed "Percentage" is always `-inf%` (dead/unused variable — see §4).

### 1.5 `model.py` — Orphaned Actor/Critic Networks

Defines `Actor` and `Critic` as `torch.nn.Module` subclasses with a classic DDPG-style 2-hidden-layer MLP architecture (`fc1`/`fc2`/`fc3`, fan-in weight initialization via `hidden_init`). Comments follow the standard Udacity Deep-RL-Nanodegree template phrasing ("Actor (Policy) Model", "Critic (Value) Model"). **Neither class is imported, instantiated, or referenced anywhere else in the repository.** No training loop, optimizer, replay buffer, or environment binding exists for these networks — they are unused scaffolding, not part of the active PPO/A2C pipeline described in the README.

### 1.6 Baseline / Heuristic Comparison

There is **no invoked baseline** anywhere in the codebase. `rectpack.newPacker` is imported in both `gym_env.py` and `model_ppo.py`, and `gym_env.py` defines a `recpack()` method that would compute a rectangle-packing layout — but this method is dead code (never called), and there is no script, function, or output that runs a greedy/heuristic packer and records its utilization for comparison against the RL agent. No comparison numbers, tables, or logs referencing `rectpack` output exist.

---

## 2. Reward Design

There is no dedicated reward module — the reward is computed inline inside each environment's `step()` method, and the two copies define **different** reward functions despite modeling the same task.

### 2.1 Shared underlying metric: packing ratio

Both files compute the same base quantity every step:

```python
bounding_box_area   = self._calculate_bounding_box_area()   # axis-aligned bbox enclosing all polygons' current positions
total_polygon_area   = sum(self._calculate_polygon_area(p.scaled_points) for p in self.polygons)  # sum of each polygon's own area (shoelace formula), NOT accounting for overlap
self.ratio = (total_polygon_area / bounding_box_area) * 100
```

- **Bounding box area** (`_calculate_bounding_box_area`): computed from `min`/`max` of each polygon's `x`, `y`, and its *own* `Scaled_width`/`scaled_height` (i.e., each polygon's own axis-aligned footprint, not its rotated silhouette) across all polygons currently placed.
- **Total polygon area** (`_calculate_polygon_area`): the shoelace formula applied to each polygon's static `scaled_points` list (its shape at whatever rotation it currently has), summed across all polygons.
- This single ratio — "sum of piece areas" over "bounding box area", expressed as a percentage — is the **only** utilization/efficiency signal computed anywhere in the codebase. **Space utilization and packing efficiency are not two separate measured quantities that get balanced against each other; they are the same scalar (`self.ratio`) used for both concepts.** There is no separate term, weight, or coefficient anywhere that trades one off against the other.
- Because `total_polygon_area` is a simple sum of individual polygon areas, it does not decrease when polygons overlap — the ratio can nominally read close to 100% even with overlapping (invalid) placements, since overlap is tracked only by the separate boolean collision-check functions (`overlap`/`check_all_collisions`), not by the reward's area calculation.

### 2.2 `gym_env.py` reward

```python
reward = self.ratio         # i.e. reward = (total_polygon_area / bounding_box_area) * 100
done   = (self.ratio == 100)
```

A block of alternative reward shaping is present but fully commented out and inactive:
```python
# reward = self.ratio - self.max_dist(self.polygons)
# if prv_bb <= bounding_box_area: reward -= 1000
# else: reward += 1
# if self.ratio == 100 or self.check_all_collisions(self.polygons): done = True
```
None of this (a distance-based shaping term via `max_dist`, a bounding-box-shrink bonus/penalty, or a collision-triggered episode end) is active in the code path that actually runs. As written, the episode only ends when the ratio hits exactly 100 (i.e., zero wasted space) — collisions do **not** end the episode or penalize reward in the live code path.

### 2.3 `model_ppo.py` reward

```python
self.score = (total_polygon_area / bounding_box_area) * 100   # identical ratio, renamed "score"
reward = (self.score) ** 3
done   = (self.score == 100)
```

Here the same ratio is cubed. This is the only place the two environments' reward functions diverge, and there is no in-code explanation, config flag, or comment justifying the cubic exponent or why it differs from the linear version in `gym_env.py`.

### 2.4 Reward parameterization

There is no reward configuration surface at all: no weight coefficients, no config file, no CLI flags, no environment constructor arguments for reward shape. Changing the reward requires editing the `step()` method's source directly in one or both files.

---

## 3. Current Results

**No quantitative results, benchmark tables, plots, or logs are present anywhere in the repository.** Specifically:

- No saved metrics files (no CSV/JSON logs of utilization %, reward curves, or episode counts).
- No generated plots — `matplotlib.pyplot` is imported in both files but `plt.` is never called to render or save a figure anywhere in the codebase, despite the README claiming "📈 Visualizations of agent performance over episodes."
- No persisted comparison against `rectpack` or any other heuristic — as noted in §1.6, the packer code path is never invoked.
- No trained model artifacts are committed to the repo (and `gym_env.py`'s A2C run doesn't even save one, since `model.save(...)` is commented out there).
- The only "result" surfaces are `print()` statements at runtime: `gym_env.py` prints `Best Score: {best_score}` (the best `ratio` seen across the run) and, at the very end, the final position list `v`. `model_ppo.py` prints `points`, `Best Score: {best_score}` (the best cubed-reward value, not a percentage), and `Percentage: {best_ratio}%` — but `best_ratio` is never updated from its initial `-inf`, so that line always prints `-inf%`.
- The README's claimed metrics ("Material utilization, packing density, placement time") and dataset ("albano_2007-05-15 (standard benchmark for 2D bin packing)") are **not** reflected in the code: there is no placement-time instrumentation, no packing-density metric distinct from the utilization ratio already described, and no loader or reference to any `albano_2007-05-15` (or any other external) dataset file — the 22 polygons are hand-typed literal coordinate lists embedded directly in `_create_polygons()` in both files.
- There is consequently **no reported baseline number, no reported RL result, and no reported % improvement of one over the other** anywhere in the repository (code, README, or git history).

---

## 4. Gaps & Limitations

### Correctness / logic issues in the running code
- **Non-terminating outer loop in `gym_env.py`:** `ps = -float('inf')` is set once at module scope and never reassigned; the loop condition `while c == 0` combined with `if ps >= best_score: c += 1` means `c` can never become nonzero through that check, so the alternating A2C training loop has no natural exit condition in the code as written.
- **Dead/unused variable in `model_ppo.py`:** `best_ratio` is initialized to `-inf` and never updated, so the final printed percentage is always meaningless.
- **`gym_env.py`'s per-episode loop takes exactly one step per "episode":** the `for episode in range(num_episodes)` loop calls `env.reset()` then a single `model.predict()`/`env.step()`, not a rollout to `done` — so "episode" here does not correspond to a full packing trajectory, only a single transform of one polygon.
- **`model_ppo.py`'s step budget (`episode_steps < 20000`) is a global counter shared across all 3 episodes**, not reset per episode, so later episodes get progressively fewer usable steps.
- **Reward's area ratio does not penalize overlap:** because `total_polygon_area` sums individual polygon areas regardless of overlap, an invalid (overlapping) layout can score arbitrarily close to the same ratio as a valid tightly-packed layout; only the separate, reward-independent collision-check functions detect overlap, and (per §2.2) they don't feed back into `done`/`reward` in the live code path of `gym_env.py`.
- **Perf/resource smell:** `Polygon.move()` in both files constructs a brand-new `MovingPolygonsEnv()` instance (which calls `pygame.init()`, loads a font, and in `model_ppo.py` opens a display window) just to call its `check_all_collisions()`/`rotate_polygon()` methods, on every single move — this happens on every environment step, for every action.
- **Two independently-forked copies of the same environment** (`gym_env.py` vs `model_ppo.py`) differ in `Polygon.speed` (5 vs 50), reward function (linear vs cubed ratio), termination condition semantics, collision-check implementation, and whether rendering is active — with no shared base class or import, so a fix or change made in one is not reflected in the other.

### Testing
- No test suite, no test directory, and no assertions anywhere in the repository. Core geometry helpers (`_calculate_polygon_area`'s shoelace formula, `_calculate_bounding_box_area`, `overlap`) have no unit tests validating them against known shapes/areas.

### Hardcoded assumptions
- The 22-polygon shape set (exact vertex coordinates and colors) is hardcoded as Python literals in `_create_polygons()`, duplicated identically in both environment files. A commented-out block shows the code once generated random polygons instead, but this path is dead.
- `device='cuda'` is hardcoded in `gym_env.py`'s `A2C(...)` construction — the script will fail to run as-is on a machine without CUDA (no CPU fallback logic).
- Screen/grid dimensions (`WIDTH, HEIGHT = 4000, 4000`, `SCREEN_SIZE = (800, 800)`, observation size `64×64`) are fixed constants, not derived from the actual polygon set or made configurable.
- `model_ppo.py` unconditionally opens a real `pygame.display` window in `__init__`, which requires a display (or a dummy SDL video driver) to construct the environment at all — it cannot run in a truly headless context without an external workaround.

### Reward space exploration
- Only two reward variants have ever been implemented (linear ratio, cubed ratio) and one additional shaping idea (`ratio - max_dist`, plus a bounding-box-shrink bonus/penalty) exists only as commented-out, never-executed code. No sweep, ablation, or comparison of reward variants has been run or recorded. There is no parameterized reward (e.g., configurable weights/exponents) to make such a sweep possible without editing source.

### Logging / instrumentation
- No experiment tracking system (no MLflow, Weights & Biases, or similar) is wired in.
- TensorBoard logging exists only via SB3's built-in `tensorboard_log`/`tb_log_name` arguments (`gym_env.py` only; `model_ppo.py` does not pass `tensorboard_log` to `PPO` at all, so no TensorBoard output is produced by that script).
- The `Monitor` wrapper (which records episode reward/length to disk) is used in `gym_env.py` but not in `model_ppo.py`.
- No structured logging of per-step or per-episode utilization, reward, or collision counts to any file; the only feedback is ad hoc `print()` statements.
- The `RewardLogging(BaseCallback)` class is fully commented out in `gym_env.py` and never used; `EvalCallback` is imported but never instantiated in either file.

### Autonomous / unattended-experiment blockers
- **No checkpointing:** `gym_env.py` never calls `model.save(...)` (commented out) — a crash or interruption loses all training progress with no way to resume. `model_ppo.py` saves only once, at the very end of its single run.
- **No experiment/run naming or isolation:** repeated runs write to the same fixed directories (`models/A2C`, `logs`) and the same fixed save filename (`ppo_polygon_packing`), so concurrent or repeated unattended runs would overwrite each other's outputs.
- **No config/hyperparameter parameterization:** learning rate, timestep budgets, episode counts, and reward shape are all literal constants inline in the training scripts; there is no CLI argument parser, YAML/JSON config, or environment-variable override, so running a hyperparameter or reward sweep requires directly editing source code for each run.
- **No seeding:** `reset(self, seed=None)` accepts a `seed` argument but never uses it (no `np.random.seed`/`random.seed` call tied to it), and `random.randint` calls elsewhere in the environment are not seeded — runs are not reproducible.
- **The non-terminating outer loop in `gym_env.py`** (see above) means that script, as written, cannot be run to completion unattended at all without manual interruption.
- **No evaluation/benchmarking harness:** there is no script that loads a saved model and reports held-out or standardized metrics; "evaluation" only happens inline during training via ad hoc best-score tracking, using the exact same fixed polygon set and reward the model was trained on.

---

## 5. Setup Requirements

### Declared dependencies (`requirements.txt`, unpinned — no version numbers specified)
```
numpy
pandas
opencv-python
pygame
gymnasium
matplotlib
shapely
rectpack
stable-baselines3
```
`torch` is imported directly in `model.py` (for the orphaned Actor/Critic networks) but is **not** listed in `requirements.txt` — it is presumably pulled in transitively as a `stable-baselines3` dependency, but this is not guaranteed by any pin.

### Runtime/environment needs not captured in `requirements.txt`
- A CUDA-capable GPU and CUDA-enabled PyTorch build, because `gym_env.py` hardcodes `device='cuda'` for its `A2C` model.
- A display (or a virtual framebuffer / SDL dummy video driver such as `SDL_VIDEODRIVER=dummy`) for `pygame.init()` / `pygame.display.set_mode()` — required unconditionally by `model_ppo.py`'s `MovingPolygonsEnv.__init__`, and by `pygame.init()` in `gym_env.py` as well (though the latter's `pygame.display.set_mode` call is commented out).
- Directory write permissions for `models/A2C/` and `logs/` (created via `os.makedirs(..., exist_ok=True)` at import time by `gym_env.py`).

### Data assumptions
- **No external dataset file is read at runtime.** Despite the README's reference to the "albano_2007-05-15" benchmark dataset, all 22 polygon shapes (vertex coordinates and RGB colors) are literal Python lists embedded directly in `_create_polygons()` in both `gym_env.py` and `model_ppo.py`. There is no CSV/JSON/dataset loader, no file path configuration, and no code that would need such a dataset to be present on disk.

### How each script is currently run
- Both `gym_env.py` and `model_ppo.py` execute their entire training procedure as **module-level code** — there is no `if __name__ == "__main__":` guard, no CLI entry point, and no importable function boundary separating "define the environment" from "run training." Simply importing either file starts training immediately.
- Neither file takes command-line arguments; all run parameters are literal constants in source.
