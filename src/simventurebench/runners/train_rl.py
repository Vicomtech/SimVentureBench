"""Train the RL ventilation policy on the corrected archABM plant.

PPO (stable-baselines3) over :class:`simventurebench.controllers.rl_env.TrainingEnv`. Writes the model,
the per-episode monitor log and a ``training.json`` holding everything the paper
needs to report about the arm (algorithm, hyperparameters, steps, wall time, commit).

Run from the repo root::

    python -m simventurebench.runners.train_rl --seed 1
    python -m simventurebench.runners.train_rl --seed 1 --timesteps 20000 --out /tmp/rl_ppo_smoke
"""
from __future__ import annotations

from simventurebench import paths
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize  # noqa: E402

from simventurebench.controllers import rl_env  # noqa: E402
from simventurebench.protocol.config import ROOMS, TIMESTEP  # noqa: E402

MODELS_ROOT = str(paths.RESULTS / "rl_policies")
MODEL_FILE = "model.zip"

DEFAULT_TIMESTEPS: int = 1_000_000
DEFAULT_N_ENVS: int = 8

#: PPO settings that differ from the stable-baselines3 defaults. An episode is 55
#: decisions, so 256 steps per environment is ~4.7 episodes of each per update.
#:
#: ``ent_coef`` must stay 0: the reward charges at most 0.02 per step for ventilation
#: (0.005 x 4 ACH), and an entropy bonus of 0.01 is worth up to 0.028 per step over
#: 17 actions, so it outbids the energy term and the policy ventilates empty rooms
#: (attempt 1, 2026-10-01: 1.4-2.0 ACH with nobody in the room).
#: ``gamma`` 0.95 is a ~3 h horizon, several times the rooms' response time; a longer
#: one only adds the variance of the day's unavoidable tracking penalty to the return.
PPO_KWARGS: dict = {
    "n_steps": 256,
    "batch_size": 256,
    "gamma": 0.95,
    "ent_coef": 0.0,
}


def _commit() -> str:
    """Current git commit, for the training record."""
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                            capture_output=True, text=True, check=False)
    return result.stdout.strip() or "unknown"


def train(seed: int, timesteps: int, n_envs: int, out_dir: Path) -> Path:
    """Train one policy and write it with its training record.

    Args:
        seed: Seed for the policy initialisation and the environments' draws of
            room, target and training day.
        timesteps: Total environment transitions to train for.
        n_envs: Parallel simulator processes.
        out_dir: Destination directory.

    Returns:
        Path of the saved model.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    venv = make_vec_env(rl_env.TrainingEnv, n_envs=n_envs, seed=seed,
                        vec_env_cls=SubprocVecEnv, monitor_dir=str(out_dir))
    # Rescales the reward the learner sees (returns here run to several hundred), which
    # leaves the optimal policy unchanged. Observations are already scaled in rl_env,
    # so nothing has to be saved for inference; the monitor log keeps the raw reward.
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=PPO_KWARGS["gamma"])
    model = PPO("MlpPolicy", venv, seed=seed, device="cpu", verbose=1, **PPO_KWARGS)

    t0 = time.perf_counter()
    model.learn(total_timesteps=timesteps)
    elapsed_s = time.perf_counter() - t0
    venv.close()

    model_path = out_dir / MODEL_FILE
    model.save(model_path)
    record = {
        "algorithm": "PPO (stable-baselines3, MlpPolicy)",
        "seed": seed,
        "timesteps": model.num_timesteps,
        "n_envs": n_envs,
        "elapsed_s": round(elapsed_s, 1),
        "steps_per_s": round(model.num_timesteps / elapsed_s, 1),
        "ppo_kwargs": PPO_KWARGS,
        "reward_normalisation": "VecNormalize(norm_reward=True), training only",
        "rooms": ROOMS,
        "control_interval_min": TIMESTEP,
        "target_range_ppm": [rl_env.TRAIN_TARGET_MIN, rl_env.TRAIN_TARGET_MAX],
        "training_seed_range": [rl_env.TRAIN_SEED_MIN, rl_env.TRAIN_SEED_MAX],
        "reward_weights": {"track": rl_env.W_TRACK, "over": rl_env.W_OVER,
                           "energy_per_ach": rl_env.W_ENERGY},
        "observation": ["(co2 - target)/scale", "(target - outdoor)/scale",
                        "co2 trend", "previous ACH", "time of day"],
        "commit": _commit(),
    }
    (out_dir / "training.json").write_text(json.dumps(record, indent=2))
    print(f"Saved {model_path} ({model.num_timesteps} steps, {elapsed_s:.0f} s, "
          f"{record['steps_per_s']:.0f} steps/s)")
    return model_path


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, required=True, help="training replicate seed")
    parser.add_argument("--timesteps", type=int, default=DEFAULT_TIMESTEPS,
                        help=f"environment transitions (default {DEFAULT_TIMESTEPS})")
    parser.add_argument("--n-envs", type=int, default=DEFAULT_N_ENVS,
                        help=f"parallel simulator processes (default {DEFAULT_N_ENVS})")
    parser.add_argument("--out", default=None,
                        help=f"output directory (default {MODELS_ROOT}/policy<seed>)")
    args = parser.parse_args()
    out_dir = Path(args.out or f"{MODELS_ROOT}/policy{args.seed}")
    if (out_dir / MODEL_FILE).exists():
        parser.error(f"{out_dir / MODEL_FILE} exists; refusing to overwrite a trained policy")
    train(args.seed, args.timesteps, args.n_envs, out_dir)


if __name__ == "__main__":
    main()
