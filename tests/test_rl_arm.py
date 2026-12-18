"""Tests for the RL arm's training environment and inference wrapper.

The arm is only comparable to the others if (a) its reward is the one we say it is,
(b) a training day is built exactly as the evaluation runner builds a day, (c) the
policy sees the same observation in training and in inference, and (d) no training
day is one of the 100 evaluation days. These tests pin those four.

Run from the repo root::

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import random
import sys
import tempfile
import unittest
from pathlib import Path


from install_groups import require  # noqa: E402

require("rl")

import numpy as np  # noqa: E402

from simventurebench.controllers import rl_env  # noqa: E402
from simventurebench.protocol.config import ROOMS, TIMESTEP  # noqa: E402
from simventurebench.controllers.rl_controller import RLController, ppo_policy  # noqa: E402
from simventurebench.protocol.seeds import SEEDS  # noqa: E402
from simventurebench.sim.simulator import BuildingSimulator  # noqa: E402
from simventurebench.protocol.ventilation import VENT_GRID, WH_END, WH_START  # noqa: E402

TARGET = 1000.0
ENV_SEED = 7
FIXED_ACTION = 4          # 1.0 ACH
DECISIONS_PER_DAY = (WH_END - WH_START) // TIMESTEP + 1


class FixedActionModel:
    """Stands in for a trained policy; records the observations it is shown."""

    def __init__(self) -> None:
        self.seen: list[np.ndarray] = []

    def predict(self, observation, deterministic=True):
        self.seen.append(observation)
        return np.int64(FIXED_ACTION), None


class TestReward(unittest.TestCase):

    def test_at_target_only_energy_is_charged(self):
        self.assertAlmostEqual(rl_env.reward(TARGET, 2.0, TARGET), -0.01)

    def test_above_target_pays_tracking_and_overshoot(self):
        # error +100: 0.01*100 + 0.05*100 + 0.005*1
        self.assertAlmostEqual(rl_env.reward(TARGET + 100.0, 1.0, TARGET), -6.005)

    def test_below_target_pays_tracking_only(self):
        # error -100: 0.01*100 + 0 + 0.005*4
        self.assertAlmostEqual(rl_env.reward(TARGET - 100.0, 4.0, TARGET), -1.02)


class TestTrainingDaysAreHeldOut(unittest.TestCase):

    def test_seed_range_is_above_every_evaluation_seed(self):
        self.assertGreater(rl_env.TRAIN_SEED_MIN, max(SEEDS))

    def test_drawn_day_seeds_are_not_evaluation_seeds(self):
        env = rl_env.TrainingEnv()
        env.reset(seed=ENV_SEED)
        drawn = {env.day_seed}
        for _ in range(3):
            env.reset()
            drawn.add(env.day_seed)
        self.assertEqual(len(drawn), 4)
        self.assertFalse(drawn & set(SEEDS))


class TestEpisodeMatchesRunnerDay(unittest.TestCase):
    """An episode against a plain simulator day driven the way the runner drives it."""

    def setUp(self):
        self.env = rl_env.TrainingEnv()
        self.first_obs, info = self.env.reset(seed=ENV_SEED)
        self.room, self.day_seed, self.target = info["room"], info["day_seed"], info["target"]
        self.env_trace = [(info["co2"], info["people"])]
        self.env_obs = [self.first_obs]
        self.steps = 0
        terminated = False
        while not terminated:
            obs, _, terminated, _, info = self.env.step(FIXED_ACTION)
            self.env_trace.append((info["co2"], info["people"]))
            self.env_obs.append(obs)
            self.steps += 1

    def runner_day(self) -> tuple[list, FixedActionModel]:
        model = FixedActionModel()
        controller = RLController(ppo_policy(model), self.target)
        sim = BuildingSimulator(rooms=ROOMS, timestep=TIMESTEP)
        random.seed(self.day_seed)
        sim.reset()
        controller.reset()
        trace = []
        while sim.time_of_day <= WH_END:
            vent = {r: 0.0 for r in ROOMS}
            if sim.in_working_hours:
                trace.append((sim.co2[self.room], sim.people[self.room]))
                vent[self.room] = controller(sim.co2[self.room], sim.time_of_day)
            sim.step(vent)
        trace.append((sim.co2[self.room], sim.people[self.room]))
        return trace, model

    def test_one_decision_per_control_step_of_the_working_day(self):
        self.assertEqual(self.steps, DECISIONS_PER_DAY)

    def test_co2_and_occupancy_match_the_runner(self):
        trace, _ = self.runner_day()
        self.assertEqual(self.env_trace, trace)
        self.assertGreater(max(people for _, people in trace), 0)

    def test_controller_sees_the_training_observation(self):
        _, model = self.runner_day()
        self.assertEqual(len(model.seen), DECISIONS_PER_DAY)
        for trained, served in zip(self.env_obs, model.seen):
            np.testing.assert_array_equal(trained, served)

    def test_controller_returns_grid_ach(self):
        controller = RLController(ppo_policy(FixedActionModel()), TARGET)
        controller.reset()
        self.assertEqual(controller(800.0, WH_START), VENT_GRID[FIXED_ACTION])


class TestLoadingThePolicyKeepsDaysPaired(unittest.TestCase):
    """PPO.load re-seeds the global RNG; the runner builds the arm after seeding day 0."""

    def test_building_the_arm_leaves_the_global_rng_alone(self):
        from stable_baselines3 import PPO

        import simventurebench.runners.classical as runner

        with tempfile.TemporaryDirectory() as folder:
            model_path = str(Path(folder) / "model.zip")
            PPO("MlpPolicy", rl_env.TrainingEnv(), seed=ENV_SEED, device="cpu").save(model_path)
            self.addCleanup(setattr, runner, "RL_MODEL_PATH", runner.RL_MODEL_PATH)
            runner.RL_MODEL_PATH = model_path

            random.seed(SEEDS[0])
            before = random.getstate()
            runner.ARMS["rl_ppo"].build(ROOMS[0], None, TARGET)
            self.assertEqual(random.getstate(), before)


if __name__ == "__main__":
    unittest.main()
