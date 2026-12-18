"""Tests for the RL interface: PolicyController with any policy, and TrainingEnv through Gymnasium.

Run from the repo root::

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import unittest

import numpy as np

from install_groups import needs

import simventurebench as svb
from simventurebench.baselines import PolicyController, RLPPO, _load_policy
from simventurebench.controllers.rl_controller import ppo_policy
from simventurebench.protocol.ventilation import VENT_GRID

ONE_DAY = svb.Scenario(days=1, rooms=(6,))
TRAINING_STEPS = 1_000
ENV_ID_WITH_MODULE = "simventurebench.controllers.rl_env:SimVentureBench/Ventilation-v0"


class Recorded:
    """A bang-bang policy that keeps what it was shown."""

    def __init__(self) -> None:
        self.seen: list[np.ndarray] = []

    def __call__(self, observation: np.ndarray) -> int:
        self.seen.append(observation)
        return len(VENT_GRID) - 1 if observation[0] > 0 else 0


class TestPolicyController(unittest.TestCase):

    def test_a_plain_function_as_policy(self):
        policy = Recorded()
        result = svb.run(lambda room: PolicyController(room, policy), ONE_DAY)
        first = policy.seen[0]
        self.assertEqual(len(policy.seen), 55)
        self.assertEqual(first.dtype, np.float32)
        np.testing.assert_allclose(first[1:], [(1000.0 - 415.0) / 800.0, 0.0, 0.0, 0.0], rtol=1e-6)
        self.assertAlmostEqual(float(policy.seen[-1][4]), 1.0)
        rates = set(result.actions.loc[(6, 0)].unique())
        self.assertLessEqual(rates, {0.0, 4.0})
        self.assertEqual(result.information, "sensor")

    def test_an_action_off_the_levels_stops_the_run(self):
        for action in (-1, len(VENT_GRID), 3.7):
            with self.subTest(action=action), self.assertRaisesRegex(ValueError, "level index"):
                svb.run(lambda room: PolicyController(room, lambda observation: action), ONE_DAY)

    @needs("rl")
    def test_rl_ppo_is_a_policy_controller(self):
        model = _load_policy(1)
        by_class = svb.run(RLPPO, svb.Scenario(days=2))
        by_policy = svb.run(lambda room: PolicyController(room, ppo_policy(model)), svb.Scenario(days=2))
        self.assertTrue(by_policy.actions.equals(by_class.actions))
        self.assertTrue(by_policy.co2.equals(by_class.co2))


@needs("rl")
class TestTrainingEnv(unittest.TestCase):

    def test_registered_with_gymnasium(self):
        import gymnasium as gym
        from gymnasium.utils.env_checker import check_env

        # The prefixed id imports the registering module; the bare id works once it is imported.
        for env_id in (ENV_ID_WITH_MODULE, "SimVentureBench/Ventilation-v0"):
            with self.subTest(env_id=env_id):
                env = gym.make(env_id)
                self.assertIsInstance(env.unwrapped, svb.TrainingEnv)
                check_env(env.unwrapped, skip_render_check=True)

    def test_train_briefly_then_evaluate_through_run(self):
        import gymnasium as gym
        from stable_baselines3 import PPO

        model = PPO("MlpPolicy", gym.make(ENV_ID_WITH_MODULE), n_steps=250, batch_size=50,
                    seed=0, device="cpu")
        model.learn(total_timesteps=TRAINING_STEPS)
        self.assertGreaterEqual(model.num_timesteps, TRAINING_STEPS)
        result = svb.run(lambda room: PolicyController(room, ppo_policy(model)), ONE_DAY, name="trained")
        self.assertTrue(set(result.actions.loc[(6, 0)].unique()) <= set(VENT_GRID))


if __name__ == "__main__":
    unittest.main()
