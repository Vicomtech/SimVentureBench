"""What a controller is scored under, and what it is told about its room.

A :class:`Scenario` is user input, so it is checked when it is made. The protocol's
fixed parts are not fields: the scoring limit (1215 ppm), the 10-min control interval,
working hours 08:00-17:00 and the building. Changing any of them would leave the protocol.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

from simventurebench.protocol.config import N_DAYS, ROOMS
from simventurebench.protocol.seeds import SEED_LISTS
from simventurebench.protocol.stress_profiles import PROFILES
from simventurebench.protocol.ventilation import CO2_OPERATING_TARGET, CO2_OUTDOOR_PPM

#: The five day sets: ``"v1"`` is the protocol's 100 days, ``"v2"``-``"v5"`` the further sets.
DAY_SETS: tuple[str, ...] = tuple(key.split("-")[0] for key in SEED_LISTS)


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _positive(value: float | None) -> bool:
    return value is not None and math.isfinite(value) and value > 0


@dataclass(frozen=True)
class Scenario:
    """The days, rooms, operating target, sensor and plant of one run.

    Attributes:
        days: Number of days, 1-100, taken from the start of the day set.
        day_set: ``"v1"`` (the protocol's days) to ``"v5"``. Runs on different sets are
            not paired.
        rooms: A subset of the four study rooms (1, 6, 9, 14), kept in ascending order.
        target_ppm: The operating target every controller is told [ppm]. A baseline can
            override it for itself.
        sensor_noise_ppm: Standard deviation of the CO2 sensor's Gaussian noise [ppm].
        stress_profile: One of :data:`simventurebench.protocol.stress_profiles.PROFILES`,
            forced into every room in place of the seeded occupants. Needs ``days=1``.
        plant_outdoor_ppm: The plant's outdoor CO2 [ppm], also each day's starting CO2.
            Controllers are not told.
        plant_generation_lh: The plant's CO2 generation per person [L/h]. None keeps the
            building's 20.33 L/h. Controllers are not told.
    """

    days: int = N_DAYS
    day_set: str = "v1"
    rooms: tuple[int, ...] = tuple(ROOMS)
    target_ppm: float = CO2_OPERATING_TARGET
    sensor_noise_ppm: float = 0.0
    stress_profile: str | None = None
    plant_outdoor_ppm: float = CO2_OUTDOOR_PPM
    plant_generation_lh: float | None = None

    def __post_init__(self) -> None:
        _require(self.day_set in DAY_SETS, f"day_set {self.day_set!r} is not one of {DAY_SETS}")
        n_days = len(SEED_LISTS[self.seed_list])
        _require(isinstance(self.days, numbers.Integral) and not isinstance(self.days, bool)
                 and 1 <= self.days <= n_days, f"days must be a whole number from 1 to {n_days}, got {self.days!r}")
        object.__setattr__(self, "days", int(self.days))
        rooms = tuple(self.rooms)
        _require(len(rooms) > 0 and set(rooms) <= set(ROOMS) and len(set(rooms)) == len(rooms),
                 f"rooms must be distinct rooms out of {tuple(ROOMS)}, got {rooms}")
        object.__setattr__(self, "rooms", tuple(sorted(rooms)))
        _require(math.isfinite(self.target_ppm) and self.target_ppm > CO2_OUTDOOR_PPM,
                 f"target_ppm must lie above outdoor CO2 ({CO2_OUTDOOR_PPM:g} ppm), got {self.target_ppm}")
        _require(math.isfinite(self.sensor_noise_ppm) and self.sensor_noise_ppm >= 0,
                 f"sensor_noise_ppm must be 0 or more, got {self.sensor_noise_ppm}")
        _require(self.stress_profile is None or self.stress_profile in PROFILES,
                 f"stress_profile {self.stress_profile!r} is not one of {PROFILES}")
        _require(self.stress_profile is None or self.days == 1,
                 f"a stress profile runs exactly one day; got days={self.days}")
        _require(_positive(self.plant_outdoor_ppm),
                 f"plant_outdoor_ppm must be above 0, got {self.plant_outdoor_ppm}")
        _require(self.plant_generation_lh is None or _positive(self.plant_generation_lh),
                 f"plant_generation_lh must be above 0 or None, got {self.plant_generation_lh}")

    @property
    def seed_list(self) -> str:
        """The key of the day set in :data:`simventurebench.protocol.seeds.SEED_LISTS`."""
        return f"{self.day_set}-100d"

    @property
    def is_protocol(self) -> bool:
        """True when a run can be set beside the deposit's runs of record on its day set.

        That needs the full 100 days in all four rooms, the protocol's target, a
        noise-free sensor, the seeded occupants and the unchanged plant.
        """
        return self == Scenario(day_set=self.day_set)


@dataclass(frozen=True)
class RoomInfo:
    """What a controller is told about its room when it is built.

    Attributes:
        room: The room id.
        name: The room's name as the paper prints it, e.g. "Small meeting room".
        volume_m3: The room's volume [m³].
        design_occupancy: The room's design occupancy [people].
        target_ppm: The scenario's operating target [ppm].
    """

    room: int
    name: str
    volume_m3: float
    design_occupancy: int
    target_ppm: float
