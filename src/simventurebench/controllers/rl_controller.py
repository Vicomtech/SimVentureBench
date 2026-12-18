"""Inference wrappers that run an RL policy as one room's controller.

:class:`ObservationTracker` builds the policy's observation for training
(:class:`simventurebench.controllers.rl_env.TrainingEnv`) and inference alike. It needs no
gymnasium, so a policy from any RL library can be evaluated.

:class:`RLController` has the same shape as the other time-aware arms of
:mod:`simventurebench.runners.classical` (``reset()`` once per day, then
``__call__(co2, time_of_day)`` per control step), so the policy is run, logged and
scored by exactly the code that runs PID and MPC.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

from simventurebench.protocol.seeds import isolate_global_rng
from simventurebench.protocol.ventilation import (
    CO2_OUTDOOR_PPM,
    CO2_SCORING_LIMIT,
    VENT_GRID,
    VENT_MAX,
    WH_END,
    WH_START,
)

# ── Observation scaling ──────────────────────────────────────────────────────
# Fixed divisors (not running statistics) so inference needs no normaliser file.
PPM_SCALE: float = CO2_SCORING_LIMIT - CO2_OUTDOOR_PPM
TREND_SCALE_PPM: float = 100.0

#: A policy: the five-value observation of :class:`ObservationTracker` -> the index of a
#: ventilation level in :data:`simventurebench.protocol.ventilation.VENT_GRID` (0-16).
Policy = Callable[[np.ndarray], Any]


class ObservationTracker:
    """Builds the policy's observation and carries the two values it remembers.

    Args:
        target: Operating target [ppm] the policy is asked to track.
        co2_outdoor: Outdoor CO2 the controller assumes [ppm].
    """

    def __init__(self, target: float, co2_outdoor: float = CO2_OUTDOOR_PPM) -> None:
        self.target = target
        self.co2_outdoor = co2_outdoor
        self._prev_co2: float | None = None
        self._prev_ach: float = 0.0

    def reset(self) -> None:
        """Forget the previous day."""
        self._prev_co2 = None
        self._prev_ach = 0.0

    def observe(self, co2: float, time_of_day: float) -> np.ndarray:
        """Return the observation for this control step and remember ``co2``.

        Args:
            co2: CO2 reading [ppm].
            time_of_day: Simulation minute of the day.
        """
        trend = 0.0 if self._prev_co2 is None else co2 - self._prev_co2
        self._prev_co2 = co2
        return np.array(
            [
                (co2 - self.target) / PPM_SCALE,
                (self.target - self.co2_outdoor) / PPM_SCALE,
                trend / TREND_SCALE_PPM,
                self._prev_ach / VENT_MAX,
                (time_of_day - WH_START) / (WH_END - WH_START),
            ],
            dtype=np.float32,
        )

    def acted(self, ach: float) -> None:
        """Record the action taken on the last observation."""
        self._prev_ach = ach


def ppo_policy(model: Any) -> Policy:
    """A stable-baselines3 model as a :data:`Policy`: its deterministic prediction."""
    return lambda observation: model.predict(observation, deterministic=True)[0]


class RLController:
    """A policy acting on one room.

    Args:
        policy: Maps the observation to a level index; :func:`ppo_policy` wraps a trained
            stable-baselines3 model, which is stateless and shared between rooms (the
            per-room memory lives in the tracker).
        co2_target: Operating target [ppm] the policy is asked to track.
        co2_outdoor: Outdoor CO2 the controller assumes [ppm].
    """

    def __init__(self, policy: Policy, co2_target: float,
                 co2_outdoor: float = CO2_OUTDOOR_PPM) -> None:
        self._policy = policy
        self._tracker = ObservationTracker(target=co2_target, co2_outdoor=co2_outdoor)

    def reset(self) -> None:
        """Clear the previous day's CO2 and action."""
        self._tracker.reset()

    def __call__(self, co2: float, time_of_day: float) -> float:
        """Return the mechanical ventilation rate [ACH] for this control step."""
        observation = self._tracker.observe(co2, time_of_day)
        # Deterministic prediction draws nothing today; the guard keeps the seeded
        # occupancy paired even if a library version starts to.
        with isolate_global_rng():
            action = self._policy(observation)
        index = int(action)
        if index != action or not 0 <= index < len(VENT_GRID):
            raise ValueError(f"the policy returned {action!r}; an action is a level index, "
                             f"a whole number from 0 to {len(VENT_GRID) - 1}")
        ach = VENT_GRID[index]
        self._tracker.acted(ach)
        return ach
