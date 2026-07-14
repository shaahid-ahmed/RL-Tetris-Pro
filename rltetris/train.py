"""Training helpers with checkpointing, W&B offline tracking, and a per-variant
timeout (Milestone 3).

The bare ``train_ppo`` from M2 is kept as a thin wrapper; the real entry point is
:func:`train_variant`, which writes per-run artifacts (checkpoints + final model)
into an isolated run directory, optionally logs to Weights & Biases in offline
mode, and stops when a wall-clock timeout is hit.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional

from rltetris.reward import RewardConfig


def _tensorboard_dir(run_dir: str) -> Optional[str]:
    """Return a TensorBoard log dir only if tensorboard is importable; otherwise
    None. W&B (offline) is the primary tracker, so TB is a best-effort extra and
    must never be a hard dependency."""
    try:
        import tensorboard  # noqa: F401

        return os.path.join(run_dir, "tb")
    except Exception:
        return None


def resolve_device(device: Optional[str] = None) -> str:
    """Auto-detect the compute device unless one is explicitly requested.
    Replaces the repo's hardcoded ``device='cuda'`` (SPEC section 4)."""
    if device is not None:
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _make_timeout_callback(timeout_s: Optional[float]):
    """A SB3 callback that stops training once ``timeout_s`` wall-clock elapses.
    This is the per-variant safety valve from budget.py."""
    from stable_baselines3.common.callbacks import BaseCallback

    class TimeoutCallback(BaseCallback):
        def __init__(self, timeout_s: float):
            super().__init__()
            self.timeout_s = timeout_s
            self._t0 = None
            self.timed_out = False

        def _on_training_start(self) -> None:
            self._t0 = time.time()

        def _on_step(self) -> bool:
            if self.timeout_s is not None and (time.time() - self._t0) >= self.timeout_s:
                self.timed_out = True
                return False  # stop training early
            return True

    return TimeoutCallback(timeout_s) if timeout_s else None


@dataclass
class TrainOutcome:
    run_dir: str
    model_path: str
    timesteps_requested: int
    timesteps_completed: int
    timed_out: bool
    wall_clock_s: float
    wandb_run_id: Optional[str]


def train_variant(
    reward_config: RewardConfig,
    timesteps: int,
    run_dir: str,
    seed: int = 0,
    max_steps: int = 880,
    device: Optional[str] = None,
    n_steps: int = 2048,
    batch_size: int = 256,
    n_epochs: int = 10,
    learning_rate: float = 3e-4,
    ent_coef: float = 0.01,
    checkpoint_freq: int = 10000,
    timeout_s: Optional[float] = None,
    use_wandb: bool = True,
    wandb_project: str = "rl-tetris-pro",
    variant_id: Optional[str] = None,
    verbose: int = 0,
):
    """Train PPO for one reward variant, with checkpoints and optional W&B
    (offline) logging. Returns ``(model, TrainOutcome)``.

    Artifacts written under ``run_dir``:
      * ``checkpoints/`` -- periodic ``CheckpointCallback`` saves (resume support)
      * ``model.zip``    -- final model
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList

    from rltetris.env import MovingPolygonsEnv

    os.makedirs(run_dir, exist_ok=True)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    device = resolve_device(device)

    wandb_run = None
    wandb_callback = None
    if use_wandb:
        # Offline mode: no credentials needed, nothing leaves the machine until
        # an explicit `wandb sync`. Resolved decision in PLAN.md.
        os.environ.setdefault("WANDB_MODE", "offline")
        try:
            import wandb
            from wandb.integration.sb3 import WandbCallback

            wandb_run = wandb.init(
                project=wandb_project,
                id=variant_id,
                name=variant_id,
                dir=run_dir,
                config={
                    "reward_config": reward_config.to_dict(),
                    "timesteps": timesteps,
                    "seed": seed,
                    "max_steps": max_steps,
                    "device": device,
                },
                reinit=True,
                mode=os.environ.get("WANDB_MODE", "offline"),
            )
            wandb_callback = WandbCallback(verbose=0)
        except Exception as e:  # W&B is optional; never let it break training
            print(f"[wandb] disabled ({e})")
            wandb_run = None

    def _factory():
        return MovingPolygonsEnv(reward_config=reward_config, max_steps=max_steps)

    env = DummyVecEnv([_factory])
    env.seed(seed)

    model = PPO(
        "MlpPolicy",   # R1: geometric vector observation -> MLP, not CNN
        env,
        seed=seed,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        learning_rate=learning_rate,
        ent_coef=ent_coef,   # R3: entropy bonus to prevent constant-action collapse
        device=device,
        verbose=verbose,
        tensorboard_log=_tensorboard_dir(run_dir),
    )

    callbacks = [CheckpointCallback(save_freq=checkpoint_freq, save_path=ckpt_dir, name_prefix="ckpt")]
    timeout_cb = _make_timeout_callback(timeout_s)
    if timeout_cb is not None:
        callbacks.append(timeout_cb)
    if wandb_callback is not None:
        callbacks.append(wandb_callback)

    t0 = time.time()
    model.learn(total_timesteps=int(timesteps), callback=CallbackList(callbacks))
    wall = time.time() - t0

    model_path = os.path.join(run_dir, "model.zip")
    model.save(model_path)

    if wandb_run is not None:
        try:
            wandb_run.finish()
        except Exception:
            pass

    outcome = TrainOutcome(
        run_dir=run_dir,
        model_path=model_path,
        timesteps_requested=int(timesteps),
        timesteps_completed=int(model.num_timesteps),
        timed_out=bool(timeout_cb.timed_out) if timeout_cb is not None else False,
        wall_clock_s=wall,
        wandb_run_id=(wandb_run.id if wandb_run is not None else None),
    )
    return model, outcome


def train_ppo(
    reward_config: RewardConfig,
    timesteps: int,
    seed: int = 0,
    max_steps: int = 880,
    device: Optional[str] = None,
    n_steps: int = 2048,
    batch_size: int = 256,
    n_epochs: int = 10,
    learning_rate: float = 3e-4,
    ent_coef: float = 0.01,
    verbose: int = 0,
    tensorboard_log: Optional[str] = None,
    tb_log_name: str = "PPO",
):
    """Lightweight trainer used by M2 baseline freezing / learning-curve checks
    (no checkpoint/W&B). Returns just the model."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from rltetris.env import MovingPolygonsEnv

    def _factory():
        return MovingPolygonsEnv(reward_config=reward_config, max_steps=max_steps)

    env = DummyVecEnv([_factory])
    env.seed(seed)
    model = PPO(
        "MlpPolicy", env, seed=seed, n_steps=n_steps, batch_size=batch_size,
        n_epochs=n_epochs, learning_rate=learning_rate, ent_coef=ent_coef,
        device=resolve_device(device), verbose=verbose, tensorboard_log=tensorboard_log,
    )
    model.learn(total_timesteps=int(timesteps), tb_log_name=tb_log_name)
    return model
