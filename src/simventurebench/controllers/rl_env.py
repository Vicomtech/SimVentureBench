"""Training environment, observation and reward for the reinforcement-learning arm.

The policy is trained on the same plant every other arm is evaluated on:
:class:`simventurebench.sim.simulator.BuildingSimulator` over archABM, shared simulation, the
protocol's rooms and control interval. One episode is one room over one working
day; the room, the day's occupancy seed and the CO2 target are redrawn each episode,
so a single policy serves all rooms and the whole ``--co2-target`` sweep.

What the policy observes is deliberately no more than the LLM arms see (CO2, its own
previous action, time of day) plus the one-step CO2 trend. It does **not** see the
occupant count; adding it would be an informational advantage that has to be
declared.

The reward::

    error  = CO2 - target
    reward = -(0.01 * |error| + 0.05 * max(0, error) + 0.005 * action)

where ``target`` is the episode's CO2 target [ppm] and ``action`` is the mechanical
rate in ACH (0-4), not the action index (0-16).

:class:`~simventurebench.controllers.rl_controller.ObservationTracker` is the single source of
the observation for both training (:class:`TrainingEnv`) and inference
(:mod:`simventurebench.controllers.rl_controller`), so the two cannot drift apart.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np


from simventurebench.protocol.config import CONFIG, ROOMS, TIMESTEP  # noqa: E402
from simventurebench.protocol.seeds import SEEDS  # noqa: E402
from simventurebench.controllers.rl_controller import ObservationTracker  # noqa: E402
from simventurebench.sim.simulator import BuildingSimulator  # noqa: E402
from simventurebench.protocol.ventilation import (  # noqa: E402
    CO2_SCORING_LIMIT,
    VENT_GRID,
    WH_END,
    WH_START,
)

# ── Reward (the original environment's weights) ──────────────────────────────
W_TRACK: float = 0.01
W_OVER: float = 0.05
W_ENERGY: float = 0.005

# ── Target range sampled in training [ppm] ───────────────────────────────────
# The operating-target sweep runs every arm at targets 915-1215; the policy is trained
# across exactly that span so no sweep point is an extrapolation.
TRAIN_TARGET_MIN: float = CO2_SCORING_LIMIT - 300.0
TRAIN_TARGET_MAX: float = CO2_SCORING_LIMIT

# ── Training occupancy seeds ─────────────────────────────────────────────────
# The evaluation list (simventurebench.protocol.seeds.SEEDS, "v1-100d") was sampled from
# [1_000_000, 9_999_999]. Training days are drawn from above that range, so all
# 100 evaluation days are held out by construction.
TRAIN_SEED_MIN: int = 10_000_000
TRAIN_SEED_MAX: int = 2**31 - 1
assert max(SEEDS) < TRAIN_SEED_MIN, "training seeds would overlap the evaluation list"

# ── Observation ──────────────────────────────────────────────────────────────
# ObservationTracker and its scaling live in simventurebench.controllers.rl_controller, which
# needs no gymnasium, so a policy from any RL library can be evaluated (svb's PolicyController).
OBS_DIM: int = 5
OBS_BOUND: float = 10.0

#: The Gymnasium id of :class:`TrainingEnv`, registered when this module is imported:
#: ``gymnasium.make("simventurebench.controllers.rl_env:SimVentureBench/Ventilation-v0")``.
ENV_ID: str = "SimVentureBench/Ventilation-v0"


def reward(co2: float, ach: float, target: float) -> float:
    """The original environment's per-step reward.

    Args:
        co2: Room CO2 after the action was applied for one control interval [ppm].
        ach: Mechanical ventilation rate applied [ACH].
        target: Operating target the policy is tracking [ppm].

    Returns:
        The (non-positive) reward.
    """
    error = co2 - target
    return -(W_TRACK * abs(error) + W_OVER * max(0.0, error) + W_ENERGY * ach)


class TrainingEnv(gym.Env):
    """One room, one working day of the shared archABM simulation.

    The episode reproduces the evaluation runner's day exactly: the global RNG is
    seeded immediately before the engine is built, mechanical ventilation is 0.0
    until ``WH_START``, and the policy acts on every control step up to and
    including ``WH_END``. The evening is not simulated; no arm acts in it.

    Args:
        rooms: Rooms of the shared simulation; one is drawn per episode.
        timestep: Control interval [min].
        config: archABM config (None = the default the runners use).
        target_range: Inclusive range the episode's CO2 target is drawn from [ppm].
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        rooms: list[int] = ROOMS,
        timestep: int = TIMESTEP,
        config: Any = CONFIG,
        target_range: tuple[float, float] = (TRAIN_TARGET_MIN, TRAIN_TARGET_MAX),
    ) -> None:
        self._rooms = list(rooms)
        self._target_range = target_range
        self._sim = BuildingSimulator(config=config, rooms=self._rooms, timestep=timestep)
        self._tracker = ObservationTracker(target=target_range[0])
        self.room: int = self._rooms[0]
        self.day_seed: int = TRAIN_SEED_MIN
        self.action_space = gym.spaces.Discrete(len(VENT_GRID))
        self.observation_space = gym.spaces.Box(
            -OBS_BOUND, OBS_BOUND, shape=(OBS_DIM,), dtype=np.float32
        )

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        """Start a new day in a newly drawn room, with a newly drawn target."""
        super().reset(seed=seed)
        # Draws come from gymnasium's private generator, never the global `random`
        # stream archABM builds the occupancy from (see simventurebench.protocol.seeds).
        self.room = int(self.np_random.choice(self._rooms))
        self.day_seed = int(self.np_random.integers(TRAIN_SEED_MIN, TRAIN_SEED_MAX))
        self._tracker = ObservationTracker(target=float(self.np_random.uniform(*self._target_range)))

        random.seed(self.day_seed)
        self._sim.reset()
        idle = {r: 0.0 for r in self._rooms}
        while self._sim.time_of_day < WH_START:
            self._sim.step(idle)
        return self._observe(), self._info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Apply one ventilation level for one control interval."""
        ach = VENT_GRID[int(action)]
        vent = {r: 0.0 for r in self._rooms}
        vent[self.room] = ach
        self._sim.step(vent)
        self._tracker.acted(ach)
        step_reward = reward(self._sim.co2[self.room], ach, self._tracker.target)
        terminated = self._sim.time_of_day > WH_END
        return self._observe(), step_reward, terminated, False, self._info()

    def _observe(self) -> np.ndarray:
        return self._tracker.observe(self._sim.co2[self.room], self._sim.time_of_day)

    def _info(self) -> dict:
        return {
            "room": self.room,
            "day_seed": self.day_seed,
            "target": self._tracker.target,
            "co2": self._sim.co2[self.room],
            "people": self._sim.people[self.room],
        }


if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point=TrainingEnv)
