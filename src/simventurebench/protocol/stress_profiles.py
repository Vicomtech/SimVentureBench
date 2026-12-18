"""Pistochini et al. (2023) method-of-test occupancy profiles, forced into archABM.

The stress-profile runs transplant the *inputs* of Pistochini's laboratory test -- two occupancy
schedules (his Fig. 2) at three densities (Table 1) -- and his tolerance-band
scoring, not his CO2 curves: his chamber is not our rooms.

**Scaling is authority-matched.** At each density his peak generation needs a fixed
share of his maximum outdoor air to hold the setpoint (600 ppm above outdoor):
``G / (600 ppm x 26.4 L/s)`` = 25 / 58 / 83 %. Each room here gets the fractional
person count whose steady-state need at our operating target is the same share of
our maximum total airflow (``VENT_MAX + NATURAL_VENT_ACH``). A literal density
transplant would need 2.3x / 3.3x our maximum at medium / high and test the fan, not
the controller. Fractional counts are licensed by his own text: the density range
"could also reflect variance in occupant CO2 generation rate".

The schedules were read from Fig. 2 at 300 dpi (step: 100 % over three blocks;
gradual: 13 equal 5-minute steps up from 0.5 h to 1.5 h, hold to 3.0 h, mirrored
down to 0 at 4.0 h). Time 0 of each profile is the start of working hours.

Forcing: the room is closed to archABM's agents (``params.allow = False``) and a
simpy process sets ``num_people`` at each schedule change, flushing the air update
first so the old count applies up to the change. Validated against the piecewise
exact solution in ``tests/test_plant_physics.py``.
"""
from __future__ import annotations

from simventurebench import paths
from dataclasses import dataclass

from simventurebench.sim.simulator import BuildingSimulator
from simventurebench.protocol.ventilation import (
    CO2_OPERATING_TARGET,
    CO2_OUTDOOR_PPM,
    CO2_PER_PERSON_LS,
    NATURAL_VENT_ACH,
    VENT_MAX,
    WH_START,
)

#: Pistochini Table 1: maximum CO2 generation in his 5.2 m2 chamber [mL/s].
PISTOCHINI_PEAK_GENERATION_ML_S: dict[str, float] = {"low": 3.96, "medium": 9.24, "high": 13.20}
PISTOCHINI_SETPOINT_ABOVE_OUTDOOR_PPM: float = 600.0
PISTOCHINI_MAX_OUTDOOR_AIR_L_S: float = 26.4

GRADUAL_STEP_MIN: int = 5
GRADUAL_N_STEPS: int = 13


@dataclass(frozen=True)
class Schedule:
    """Occupancy as a fraction of peak: ``changes`` maps minute-from-start to level."""

    changes: dict[int, float]
    length_min: int


def _gradual() -> Schedule:
    rise_start, fall_start = 30, 180
    changes = {rise_start + k * GRADUAL_STEP_MIN: (k + 1) / GRADUAL_N_STEPS for k in range(GRADUAL_N_STEPS)}
    changes |= {fall_start + k * GRADUAL_STEP_MIN: (GRADUAL_N_STEPS - 1 - k) / GRADUAL_N_STEPS
                for k in range(GRADUAL_N_STEPS)}
    return Schedule(changes, length_min=270)


SCHEDULES: dict[str, Schedule] = {
    "step": Schedule({30: 1.0, 120: 0.0, 135: 1.0, 225: 0.0, 255: 1.0, 345: 0.0}, length_min=375),
    "gradual": _gradual(),
}

#: The six test profiles, named ``<schedule>-<density>``.
PROFILES: list[str] = [f"{s}-{d}" for s in SCHEDULES for d in PISTOCHINI_PEAK_GENERATION_ML_S]
#: Stress runs live apart from the protocol runs, which the classical scorer globs.
STRESS_RESULTS_ROOT: str = str(paths.RESULTS / "stress_profiles")


def authority(density: str) -> float:
    """Share of maximum outdoor air Pistochini's peak generation needs at his setpoint."""
    need_l_s = (PISTOCHINI_PEAK_GENERATION_ML_S[density] / 1000.0
                / (PISTOCHINI_SETPOINT_ABOVE_OUTDOOR_PPM * 1e-6))
    return need_l_s / PISTOCHINI_MAX_OUTDOOR_AIR_L_S


def peak_people(density: str, volume_m3: float, co2_target: float = CO2_OPERATING_TARGET,
                co2_outdoor: float = CO2_OUTDOOR_PPM) -> float:
    """Fractional occupant count whose steady-state need is ``authority`` x our maximum airflow."""
    max_airflow_m3_h = (VENT_MAX + NATURAL_VENT_ACH) * volume_m3
    need_m3_h = authority(density) * max_airflow_m3_h
    generation_m3_h_per_person = CO2_PER_PERSON_LS * 3.6
    return need_m3_h * (co2_target - co2_outdoor) * 1e-6 / generation_m3_h_per_person


def profile_parts(profile: str) -> tuple[Schedule, str]:
    schedule, density = profile.split("-")
    return SCHEDULES[schedule], density


def force_profile(sim: BuildingSimulator, profile: str) -> None:
    """Drive every simulated room with ``profile`` from working-hours start. Call after ``reset()``."""
    schedule, density = profile_parts(profile)
    env = sim._simulation.env
    for room in sim.rooms:
        place = sim._place(room)
        place.params.allow = False
        peak = peak_people(density, place.params.area * place.params.height)

        def forcer(place=place, peak=peak):
            for offset, level in sorted(schedule.changes.items()):
                yield env.timeout(WH_START + offset - env.now)
                place.update_air()
                place.num_people = level * peak
        env.process(forcer())
