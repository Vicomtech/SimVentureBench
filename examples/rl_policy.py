"""Train a policy with any RL library, then score it through svb.run beside RL-PPO.

The policy is trained with stable-baselines3 PPO, the paper's settings, on the Gymnasium
environment the paper's policies were trained on. Training draws its days from seeds
apart from the evaluation days. ``PolicyController`` takes any function from the
5-value observation to a level index, so a policy from another library goes in the same way.

    python examples/rl_policy.py                           # 20,000 steps, then 100 days: ~2.5 min
    python examples/rl_policy.py --steps 2000 --days 2     # a quick check

A short training gives a weak policy: after 20,000 steps this one ventilates near the full
rate all day, with about nine times PID-Derived's outdoor air. The paper trained each of its
ten policies for 1,000,000 steps in 8 environments, with reward normalisation
(runners/train_rl.py). Comparing with RL-PPO runs its ten policies, about 15 s each per
100 days.

Needs the rl install group: pip install "simventurebench[rl]". Nothing is written to disk.
"""
from __future__ import annotations

import argparse

import gymnasium as gym
from stable_baselines3 import PPO

import simventurebench as svb
from simventurebench.baselines import PolicyController
from simventurebench.controllers.rl_controller import ppo_policy
from simventurebench.runners.train_rl import PPO_KWARGS

#: The module prefix makes gym.make import the module that registers the environment.
ENV_ID = "simventurebench.controllers.rl_env:SimVentureBench/Ventilation-v0"
SHOWN = ["pct_time_above_limit", "air_vol_m3", "energy_kwh", "gap_vs_pid_derived", "p_holm"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--steps", type=int, default=20_000, help="training steps (default 20,000)")
    parser.add_argument("--days", type=int, default=100, help="evaluation days (default 100)")
    args = parser.parse_args()

    model = PPO("MlpPolicy", gym.make(ENV_ID), seed=0, device="cpu", **PPO_KWARGS)
    model.learn(total_timesteps=args.steps)

    # Any function from the observation to a level index works here, from any library.
    result = svb.run(lambda room: PolicyController(room, ppo_policy(model)), svb.Scenario(days=args.days),
                     name="my_ppo")
    print(svb.compare(result, ["RL-PPO"])[SHOWN].round(3).to_string())


if __name__ == "__main__":
    main()
