"""A classical-runner arm behind the library's controller interface, for the loop-equivalence tests.

It builds the arm as :data:`simventurebench.runners.classical.ARMS` does and calls it
with the runner's own call shapes, so a library run and a runner run of the same arm
differ only in their day loops.
"""
from __future__ import annotations

from functools import partial
from types import SimpleNamespace

from simventurebench.interface import Observation
from simventurebench.runners import classical
from simventurebench.scenario import RoomInfo

#: The arms the adapter covers: the ones called with the reading alone, and the reference.
SENSOR_ARMS = ("fixed_rate", "p_only", "linear_dcv", "vent_reset", "pid_derived")
REFERENCE_ARM = "occupancy_aware"


class ArmController:
    """One room's controller of a classical arm."""

    def __init__(self, arm: str, room: RoomInfo) -> None:
        if arm not in SENSOR_ARMS + (REFERENCE_ARM,):
            raise ValueError(f"the adapter does not cover {arm!r}")
        self.reference = arm == REFERENCE_ARM
        self.information = "true_state" if self.reference else "sensor"
        plant = SimpleNamespace(volume={room.room: room.volume_m3})  # what the builders read
        self.inner = classical.ARMS[arm].build(room.room, plant, room.target_ppm)

    def reset(self) -> None:
        self.inner.reset()

    def act(self, obs: Observation) -> float:
        if self.reference:
            return self.inner(obs.co2_ppm, obs.occupants)
        return self.inner(obs.co2_ppm, dt=obs.interval_min)


def arm(name: str) -> partial:
    """The factory for ``svb.run``."""
    return partial(ArmController, name)
