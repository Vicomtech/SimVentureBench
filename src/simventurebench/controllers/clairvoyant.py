"""Clairvoyant feedforward controller -- the per-run ideal normaliser.

This is Pistochini et al. (2023) Section 2.4, Eqs (2)-(4), adapted to our plant.
It is not a controller we propose: it is the *lower bound on air* that every arm
is measured against, so that a result reads "closes X % of the gap to the
clairvoyant optimum" rather than "beats the baseline we happened to tune".

Two departures from Pistochini, both forced by our simulator and both deliberate:

1. **The airflow is found numerically, not in closed form.** His Eq (4) inverts an
   explicit-Euler step. Our plant is the exact exponential solution of the box
   model (``aerosol_model_colorado.py``, ``CO2_mixing_ratio``), in which ``lambda``
   appears both in the exponent and as a divisor. That is transcendental in
   ``lambda``, so there is no algebraic inverse; we bracket and root-find instead.
   :func:`ideal_total_ach` is exact to ``XTOL``.

2. **It runs as an arm inside the simulation, not as a post-hoc analysis.**
   Reconstructing the ideal from logged CSVs requires re-integrating the plant
   from a 10-minute occupancy sample, and occupancy moves *within* the interval:
   replaying a logged 2-day 4-room run that way misses 52 % of steps by more than
   1 ppm and the worst by 418 ppm (re-measured after the 2026-09-16 plant fix).
   Running it as an arm lets the real plant
   integrate it, so the reference carries no reconstruction error at all.

The controller sees **true** CO2 and **true** current occupancy -- it bypasses
:class:`simventurebench.protocol.sensor_noise.NoisySensor` by design, because it is
the noise-free reference of the sensor-noise runs.  It has no forecast: it is
clairvoyant about *now*, and still pays for the plant's dynamics, which is what
makes it a reachable bound for a 10-minute controller rather than an unreachable
continuous-time one.

Output is left continuous, not snapped to :data:`simventurebench.protocol.ventilation.VENT_GRID`.
Pistochini's ideal drives a continuous damper and his travel ratios are reported
against it, so this matches him -- but our arms *are* discretised, which flatters
the ideal's actuator travel.
"""
from __future__ import annotations

import math

from simventurebench.protocol.ventilation import (
    CO2_OUTDOOR_PPM,
    CO2_OPERATING_TARGET,
    CO2_PER_PERSON_LS,
    NATURAL_VENT_ACH,
    VENT_MAX,
    VENT_MIN,
)

#: Root-finding tolerance on total air changes per hour.
XTOL: float = 1e-9


def step_co2(
    co2: float,
    people: float,
    total_ach: float,
    volume: float,
    dt_h: float,
    co2_outdoor: float = CO2_OUTDOOR_PPM,
) -> float:
    """Advance CO2 one timestep under the archABM well-mixed box model.

    Mirrors ``CO2_mixing_ratio`` in ``src/simventurebench/sim/archabm/aerosol_model_colorado.py``:
    the exact end-of-interval state, so one 10-minute step equals ten 1-minute
    plant updates. Validated 2026-09-16 against the real engine at forced constant
    occupancy (max error 5e-13 ppm) and against RK4 of ``dC/dt = g - lambda*C'``.

    🔴 Before that date the plant (and this mirror) used Peng & Jimenez's
    event-*average* factor ``1 - (1 - exp(-lambda*dt))/(lambda*dt)`` as the state,
    delivering ~0.47x the generation -- and the old "0.002 ppm" validation only
    showed agreement with that defect. See ``docs/simulator.md``.

    Args:
        co2:          CO2 at the start of the step [ppm].
        people:       Occupant count, held constant across the step.
        total_ach:    **Total** air changes per hour -- mechanical *plus*
                      :data:`simventurebench.protocol.ventilation.NATURAL_VENT_ACH`.
        volume:       Room volume [m3].
        dt_h:         Step duration [hours].
        co2_outdoor:  Outdoor (background) CO2 [ppm].

    Returns:
        CO2 at the end of the step [ppm].
    """
    generation_l_s = CO2_PER_PERSON_LS * people
    decay = math.exp(-total_ach * dt_h)
    steady = generation_l_s * 3.6 / total_ach / volume * (1.0 - decay) * 1e6
    return steady + decay * (co2 - co2_outdoor) + co2_outdoor


def ideal_total_ach(
    co2: float,
    people: float,
    volume: float,
    dt_h: float,
    co2_target: float = CO2_OPERATING_TARGET,
    vent_limits: tuple[float, float] = (VENT_MIN, VENT_MAX),
    co2_outdoor: float = CO2_OUTDOOR_PPM,
) -> float:
    """Smallest total ACH that holds CO2 at or below the target after one step.

    :func:`step_co2` is strictly decreasing in ``total_ach``, so the root is
    unique and plain bisection is safe.  Follows Pistochini's control law: if the
    minimum rate already undershoots the target, use the minimum -- the ideal
    never ventilates below need just to hit the setpoint exactly.

    Args:
        co2:         CO2 at the start of the step [ppm].
        people:      True occupant count.
        volume:      Room volume [m3].
        dt_h:        Step duration [hours].
        co2_target:  Operating target [ppm].
        vent_limits: (min, max) *mechanical* ventilation [ACH].
        co2_outdoor: Outdoor CO2 [ppm].

    Returns:
        Total ACH (mechanical + natural), clamped to the achievable range.
    """
    lo = vent_limits[0] + NATURAL_VENT_ACH
    hi = vent_limits[1] + NATURAL_VENT_ACH

    if step_co2(co2, people, lo, volume, dt_h, co2_outdoor) <= co2_target:
        return lo
    if step_co2(co2, people, hi, volume, dt_h, co2_outdoor) > co2_target:
        return hi

    while hi - lo > XTOL:
        mid = 0.5 * (lo + hi)
        if step_co2(co2, people, mid, volume, dt_h, co2_outdoor) > co2_target:
            lo = mid
        else:
            hi = mid
    return hi


class ClairvoyantController:
    """The ideal feedforward arm: perfect knowledge of *current* occupancy.

    Args:
        volume:      Room volume [m3].
        co2_target:  Operating target [ppm].
        timestep:    Control interval [minutes].
        vent_limits: (min, max) mechanical ventilation [ACH].
        co2_outdoor: Outdoor CO2 the ideal assumes [ppm] (varied in the outdoor-CO2 runs).
    """

    def __init__(
        self,
        volume: float,
        co2_target: float = CO2_OPERATING_TARGET,
        timestep: float = 10.0,
        vent_limits: tuple[float, float] = (VENT_MIN, VENT_MAX),
        co2_outdoor: float = CO2_OUTDOOR_PPM,
    ) -> None:
        self.co2_outdoor = co2_outdoor
        self.volume = volume
        self.co2_target = co2_target
        self.dt_h = timestep / 60.0
        self.vent_limits = vent_limits

    def reset(self) -> None:
        """No state to clear -- the ideal is memoryless."""

    def __call__(self, co2: float, people: float) -> float:
        """Return the ideal *mechanical* ventilation rate [ACH].

        Args:
            co2:    True current CO2 [ppm].
            people: True current occupant count.
        """
        total = ideal_total_ach(
            co2, people, self.volume, self.dt_h,
            self.co2_target, self.vent_limits, self.co2_outdoor,
        )
        return max(self.vent_limits[0], total - NATURAL_VENT_ACH)


def gap_to_ideal_closed(arm: float, baseline: float, ideal: float) -> float:
    """Percent of the baseline-to-ideal gap that an arm closes, on one metric.

    Converts "arm A beat arm B by X" -- which invites the reply that B was badly
    chosen -- into "A closes X % of the distance to the clairvoyant optimum",
    which is anchored at both ends.  100 % means the arm matched the ideal, 0 %
    means it matched the baseline, and **negative values are meaningful**: an arm
    can be worse than the baseline (our DCV arm uses more air than fixed-rate).

    Args:
        arm:      The arm's value on the metric.
        baseline: The 0 % anchor.  Use the fixed-rate arm: it is the "Base case"
                  every other arm is a strategy against.
        ideal:    The 100 % anchor, from :class:`ClairvoyantController`.

    Returns:
        Percent of the gap closed.  ``nan`` if baseline and ideal coincide, since
        there is then no gap to close and the ratio is undefined.

    Note:
        Only meaningful on a metric where lower is better *and* the ideal is
        genuinely bounding.  On **air volume** the ideal bounds only trajectories
        that never exceed the target: an arm that breaches can and does use less
        air than the ideal, so report its exceedance beside the percentage.
    """
    denominator = baseline - ideal
    if denominator == 0:
        return float("nan")
    return 100.0 * (baseline - arm) / denominator
