"""The controller interface: what a controller sees, what it returns, and when it is called.

A controller is any object with an ``act(obs)`` method, built by ``factory(room)`` once
per room before day 0. ``factory`` is the class itself or any callable taking a
:class:`~simventurebench.scenario.RoomInfo`. Its methods:

- ``act(obs)``, required: at every control step in working hours, 55 per day. Returns
  the mechanical ventilation rate [ACH] for the next interval, a number from 0 to 4.
- ``reset()``, optional: each morning, before the day's first ``act``.
- ``end_of_day(day)``, optional: after the day's last step, with the day's
  :class:`DayRecord`, before the next day is seeded.

Two rules keep a run paired with every other run on its days:

- Leave Python's global ``random`` alone, or expect it to be reset: the simulator draws
  the occupants from it, so :func:`simventurebench.run` restores its state around every
  controller call. Use a private ``numpy.random.Generator`` for exploration noise.
- Return rates within the actuator's range. Rates are not rounded to the 17 levels;
  :func:`snap` does that, and every result reports its share of rates between levels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from simventurebench.protocol.ventilation import discretise_ach
from simventurebench.scenario import RoomInfo

#: What a controller may see, declared by its class attribute ``information``:
#:
#: - ``"sensor"`` (the default): the sensor's CO2 reading; ``occupants`` is None.
#: - ``"sensor+occupancy"``: the sensor's reading and the true head count, e.g.
#:   MPC-Forecast with the realised occupancy.
#: - ``"true_state"``: the true CO2 and the true head count. Only the reference,
#:   Occupancy-Aware, sees this.
INFORMATION_LEVELS: tuple[str, ...] = ("sensor", "sensor+occupancy", "true_state")


@dataclass(frozen=True)
class Observation:
    """What a controller is shown at one control step.

    Attributes:
        co2_ppm: The CO2 reading [ppm]: the sensor's, noisy under sensor noise, or the
            true value at the ``"true_state"`` level.
        minute: Minute of the day, 480-1020.
        day: Day index in the run, from 0.
        room: The room.
        interval_min: The control interval [min], 10.
        target_ppm: The scenario's operating target [ppm].
        limit_ppm: The scoring limit [ppm], 1215.
        occupants: The true head count at the levels that may know it, otherwise None.
    """

    co2_ppm: float
    minute: int
    day: int
    room: RoomInfo
    interval_min: int
    target_ppm: float
    limit_ppm: float
    occupants: float | None


@dataclass(frozen=True, eq=False)
class DayRecord:
    """One room's day, given to ``end_of_day``: what LLM-Tuner is shown each night.

    Attributes:
        day: Day index in the run, from 0.
        room: The room.
        minutes: The 55 working-hours minutes, 480-1020.
        readings_ppm: The CO2 at those minutes as a logging sensor reports it. Under
            sensor noise it is noisy, from a generator of its own, drawn per room in
            room order.
        actions_ach: The mechanical rates applied in the intervals ending at those minutes.
        kpis: :func:`simventurebench.analysis.kpi.compute_daily_kpis` on those readings,
            e.g. ``pct_time_above_limit``, ``exceedance_ppm_min``, ``vent_ach_h``.
    """

    day: int
    room: RoomInfo
    minutes: np.ndarray
    readings_ppm: np.ndarray
    actions_ach: np.ndarray
    kpis: dict[str, float]


class Controller(Protocol):
    """The one required method; ``reset``, ``end_of_day`` and ``information`` are optional."""

    def act(self, obs: Observation) -> float:
        """The mechanical ventilation rate [ACH] for the next interval, 0-4."""
        ...


def information_level(controller: Any) -> str:
    """The controller's declared information level, ``"sensor"`` if it declares none."""
    level = getattr(controller, "information", "sensor")
    if level not in INFORMATION_LEVELS:
        raise ValueError(f"{type(controller).__name__}.information is {level!r}, "
                         f"not one of {INFORMATION_LEVELS}")
    return level


def snap(rate: float) -> float:
    """Round a rate [ACH] to the nearest of the actuator's 17 levels (0, 0.25, ..., 4)."""
    return discretise_ach(rate)
