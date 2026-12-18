"""Classical rule-based ventilation controllers transplanted from the literature.

Three arms, each specified from a published source rather than invented here, so
that "we beat rule-based control" is a claim about the field's own strategies:

============================  ==========================================================
Arm                           Source
============================  ==========================================================
``POnlyController``           Chenari et al., strategy CS_5 -- a bare proportional law,
                              their best-performing arm and 60 % cheaper than ON/OFF.
                              The cheapest possible point on the configuration axis.
``DCVThresholdController``    Lu, Lu & Viljanen (2011) Eq. (5), itself transcribed from
                              the ASHRAE 62.1-2007 User's Manual proportional-DCV law,
                              with their 10-step actuator discretisation.
``VentilationResetController``Lu, Pang, Fu & O'Neill (2022) Eq. (3)-(4): back-solve the
                              steady-state CO2 mass balance for occupancy, then apply
                              the 62.1 VRP. The review's best field-tested rule-based
                              family, which §5.2 p.41 directs advanced controllers to be
                              compared against.
============================  ==========================================================

All three track :data:`simventurebench.protocol.ventilation.CO2_OPERATING_TARGET`, like every other arm;
KPI scoring stays at :data:`simventurebench.protocol.ventilation.CO2_SCORING_LIMIT`. All return
*mechanical* ACH -- :meth:`simventurebench.sim.simulator.BuildingSimulator.step` adds
``NATURAL_VENT_ACH`` on top -- and match the duck-typed controller contract used
by ``PIDController``: a callable plus ``reset()``.
"""
from __future__ import annotations

import math

from simventurebench.protocol.building import ROOM_DESIGN
from simventurebench.protocol.ventilation import (
    CO2_OPERATING_TARGET,
    CO2_OUTDOOR_PPM,
    CO2_PER_PERSON_LS,
    NATURAL_VENT_ACH,
    VENT_MAX,
    VENT_MIN,
    VENT_STEP,
    discretise_ach,
)

# ── ASHRAE 62.1 ventilation-rate procedure ───────────────────────────────────
# Table 6-1 "Office space" rates. Verified 2026-08-23 to reproduce the existing
# fixed-rate arm's hard-coded ACH table EXACTLY for all four study rooms
# (1.006/1.650/1.612/1.733 vs 1.00/1.65/1.61/1.73), so this is the equation that
# arm already implements -- it was simply pre-evaluated at design occupancy.
RP_L_S_PERSON: float = 2.5
RA_L_S_M2: float = 0.3

def design_per_person_l_s(
    co2_target: float = CO2_OPERATING_TARGET,
    co2_outdoor: float = CO2_OUTDOOR_PPM,
    gen_l_s_person: float = CO2_PER_PERSON_LS,
) -> float:
    """Per-person design airflow that holds CO2 at the target, ``Q = G / (C_eq - C_o)``.

    This is how Lu, Lü & Viljanen derive their own design rate (p.7: 24 L/s per
    person, "from Q = G/(C_eq - C_o) with G = 30 L/h, C_eq = 800, C_o = 450"), and
    it is **not** the same quantity as ASHRAE 62.1's :data:`RP_L_S_PERSON`.

    62.1's R_p sizes ventilation for *bioeffluents*; it is roughly 8x too small to
    hold our CO2 target, which is why the fixed-rate arm's design flow implies a
    steady state of 1776-2153 ppm at design occupancy in our four rooms --
    independently reproducing ASHRAE 2025 p.10's "about 1000 ppmv in office
    spaces ... above 2500 ppmv in conference rooms". The CO2-targeting arms (DCV,
    ventilation reset) must be sized on this rate or they are straw men; the
    fixed-rate arm keeps R_p, because being the 62.1 design flow is its definition.

    Args:
        co2_target: Equilibrium concentration the design flow should hold [ppm].
        co2_outdoor: Outdoor concentration [ppm].
        gen_l_s_person: CO2 generation per occupant [L/s].

    Returns:
        Design airflow per occupant [L/s].
    """
    return gen_l_s_person / ((co2_target - co2_outdoor) * 1e-6)


def _l_s_to_ach(flow_l_s: float, volume_m3: float) -> float:
    """Convert a volumetric flow [L/s] to air changes per hour for a room."""
    return flow_l_s * 3.6 / volume_m3


def vrp_design_ach(room_id: int) -> float:
    """Design-occupancy ventilation rate for a room, per ASHRAE 62.1 Eq. V = R_p·P_z + R_a·A_z.

    Args:
        room_id: Room ID present in :data:`ROOM_DESIGN`.

    Returns:
        Total design ventilation rate [ACH].
    """
    d = ROOM_DESIGN[room_id]
    return _l_s_to_ach(RP_L_S_PERSON * d.design_occupancy + RA_L_S_M2 * d.area_m2, d.volume_m3)


class FixedRateController:
    """Constant design-flow ventilation -- the renamed ASHRAE arm.

    Zhang/Blum's *Base* case, not a strategy: Guideline 36 is what saves 31 %
    against this. Reported as "Fixed-rate (62.1 design-flow)".
    """

    def __init__(self, room_id: int, scale: float = 1.0,
                 absolute_ach: float | None = None) -> None:
        """
        Args:
            room_id:      Room, for the ASHRAE 62.1 design lookup.
            scale:        Multiplier on the design rate (the fixed-rate sweep).
            absolute_ach: If given, use this rate directly and ignore the design
                          lookup entirely. This is what the matched-mean twins
                          need -- a constant-ACH arm pinned to another arm's
                          measured mean, which is not a multiple of design.
        """
        base = vrp_design_ach(room_id) - NATURAL_VENT_ACH if absolute_ach is None else absolute_ach
        rate = base * scale if absolute_ach is None else absolute_ach
        self.ach = max(VENT_MIN, min(VENT_MAX, rate))

    def reset(self) -> None:
        """No state to clear."""

    def __call__(self, co2: float, dt: float = 1.0) -> float:
        """Return the constant design-flow mechanical rate [ACH]."""
        return self.ach


def vrp_floor_ach(room_id: int) -> float:
    """Area-only (unoccupied) ventilation floor, the ``R_a·A_z`` term alone.

    This is Lu's ``V_ot-min`` -- "the base ventilation rate for non-occupant-related
    pollutants". A DCV arm must never fall below it: Carpenter (via Fisk p.9)
    predicts formaldehyde **1.5-3x higher** under zero-flow-below-setpoint DCV.

    Args:
        room_id: Room ID present in :data:`ROOM_DESIGN`.

    Returns:
        Minimum ventilation rate [ACH].
    """
    d = ROOM_DESIGN[room_id]
    total = _l_s_to_ach(RA_L_S_M2 * d.area_m2, d.volume_m3)
    # The mechanical remainder must be rounded UP onto the VENT_STEP grid: the
    # nearest-step rounding in discretise_ach sends a 0.05 ACH remainder to 0.0,
    # which would silently delete the floor the Carpenter/Fisk result requires.
    mech = max(0.0, total - NATURAL_VENT_ACH)
    mech_on_grid = math.ceil(mech / VENT_STEP - 1e-9) * VENT_STEP
    return NATURAL_VENT_ACH + mech_on_grid


class POnlyController:
    """Bare proportional law -- Chenari et al.'s CS_5, the cheapest arm on the effort axis.

    CS_5 is stated as a percentage of full fan output: off below 500 ppm, a linear
    ramp ``(CO2 - 500)/5`` percent between 500 and 1000 ppm, and 100 % above.
    Transplanted here as the same *shape* -- off below ``co2_off``, linear to full
    output at ``co2_full`` -- anchored on our own numbers rather than theirs, since
    their 1000 ppm ceiling is a different building code's setpoint.

    No integral, no derivative, no tuning, no per-room work.

    Args:
        room_id: Room ID (unused by the law; accepted so every arm shares a signature).
        co2_off: CO2 at or below which mechanical ventilation is off [ppm].
        co2_full: CO2 at which output saturates at ``vent_max`` [ppm].
        vent_max: Full mechanical output [ACH].
    """

    def __init__(
        self,
        room_id: int,
        co2_off: float = CO2_OUTDOOR_PPM,
        co2_full: float = CO2_OPERATING_TARGET,
        vent_max: float = VENT_MAX,
    ) -> None:
        if co2_full <= co2_off:
            raise ValueError(f"co2_full ({co2_full}) must exceed co2_off ({co2_off})")
        self.room_id = room_id
        self.co2_off = co2_off
        self.co2_full = co2_full
        self.vent_max = vent_max

    def reset(self) -> None:
        """No state to clear; present for interface parity with ``PIDController``."""

    def __call__(self, co2: float, dt: float = 1.0) -> float:
        """Return mechanical ventilation [ACH] for the current CO2 [ppm]."""
        fraction = (co2 - self.co2_off) / (self.co2_full - self.co2_off)
        return discretise_ach(max(0.0, min(1.0, fraction)) * self.vent_max)


class DCVThresholdController:
    """CO2-based DCV by the ASHRAE 62.1-2007 User's Manual proportional law.

    Lu, Lü & Viljanen (2011) Eq. (5), p.7::

        V_DCV = (C_actual - C_min) * (V_design - V_min) / (C_setpoint - C_min) + V_min

    with their parameter choices mapped onto this simulator: ``C_min`` = the
    outdoor concentration, ``C_setpoint`` = our common operating target, ``V_min``
    = the area-only VRP term (a **mandatory** floor, see :func:`vrp_floor_ach`),
    and ``V_design`` = maximum occupancy times :func:`design_per_person_l_s`, which is
    Lu's own definition of the design rate (*not* 62.1's R_p; see that function). Output is quantised into
    ``n_steps`` levels between floor and design rate, as Lu does (n = 10, p.7).

    Note that the floor is a *total* ventilation floor, so the natural
    ``NATURAL_VENT_ACH`` already supplied by the building counts toward it; the
    mechanical demand is the shortfall.

    Args:
        room_id: Room ID present in :data:`ROOM_DESIGN`.
        co2_setpoint: Target concentration at the design rate [ppm].
        co2_min: Concentration at or below which only the floor is supplied [ppm].
        n_steps: Actuator discretisation between floor and design rate.
    """

    def __init__(
        self,
        room_id: int,
        co2_setpoint: float = CO2_OPERATING_TARGET,
        co2_min: float = CO2_OUTDOOR_PPM,
        n_steps: int = 10,
    ) -> None:
        if co2_setpoint <= co2_min:
            raise ValueError(f"co2_setpoint ({co2_setpoint}) must exceed co2_min ({co2_min})")
        if n_steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}")
        self.room_id = room_id
        self.co2_setpoint = co2_setpoint
        self.co2_min = co2_min
        self.n_steps = n_steps
        self.floor_ach = vrp_floor_ach(room_id)
        d = ROOM_DESIGN[room_id]
        self.design_ach = _l_s_to_ach(
            design_per_person_l_s(co2_setpoint, co2_min) * d.design_occupancy, d.volume_m3
        )

    def reset(self) -> None:
        """No state to clear; present for interface parity with ``PIDController``."""

    def __call__(self, co2: float, dt: float = 1.0) -> float:
        """Return mechanical ventilation [ACH] for the current CO2 [ppm]."""
        fraction = (co2 - self.co2_min) / (self.co2_setpoint - self.co2_min)
        fraction = max(0.0, min(1.0, fraction))
        # Lu's n-step actuator: round up so the chosen step still meets the target.
        step = min(self.n_steps, -(-round(fraction * self.n_steps * 1e6) // int(1e6)))
        total = self.floor_ach + (step / self.n_steps) * (self.design_ach - self.floor_ach)
        return discretise_ach(max(VENT_MIN, min(VENT_MAX, total - NATURAL_VENT_ACH)))


class VentilationResetController:
    """Ventilation reset: estimate occupancy from CO2, then apply the 62.1 VRP.

    Lu, Pang, Fu & O'Neill (2022) Eq. (3)-(4). Eq. (3) is the steady-state
    single-zone mass balance ``C_ss = C_oa + 1e6 * G / (V_z / P_z)``, back-solved
    for the occupant count::

        P_hat = V_z * (C - C_oa) / (1e6 * G)

    and Eq. (4) is the breathing-zone requirement ``V_bz = R_p * P_hat + R_a * A_z``,
    with ``R_p`` taken as :func:`design_per_person_l_s` rather than 62.1's bioeffluent
    rate -- on the latter the arm cannot reach the target at any occupancy and
    collapses to its floor.

    The review names this family the best field-tested rule-based performer
    (24.1-46.2 % cost savings) and §5.2 p.41 directs that model-based controllers
    be compared against it. Unlike the threshold arms this one *estimates state*,
    which is why it is the strongest rule-based cell available to us.

    The estimate uses **total** ventilation -- mechanical plus natural -- because
    that is what actually dilutes the room. Steady state is an approximation under
    stochastic occupancy (Lu Table 2 p.21 records both over- and under-estimation
    of several persons per hour); that error is the arm's characteristic weakness
    and should be reported, not hidden.

    Args:
        room_id: Room ID present in :data:`ROOM_DESIGN`.
        co2_target: Operating target the VRP airflow is sized to hold [ppm].
        co2_outdoor: Outdoor concentration [ppm].
        gen_l_s_person: CO2 generation per occupant [L/s].
    """

    def __init__(
        self,
        room_id: int,
        co2_target: float = CO2_OPERATING_TARGET,
        co2_outdoor: float = CO2_OUTDOOR_PPM,
        gen_l_s_person: float = CO2_PER_PERSON_LS,
    ) -> None:
        self.room_id = room_id
        self.co2_target = co2_target
        self.co2_outdoor = co2_outdoor
        self.gen_l_s_person = gen_l_s_person
        self.design = ROOM_DESIGN[room_id]
        self.floor_ach = vrp_floor_ach(room_id)
        self.per_person_l_s = design_per_person_l_s(
            co2_target=co2_target, co2_outdoor=co2_outdoor, gen_l_s_person=gen_l_s_person
        )
        self._last_total_ach: float = NATURAL_VENT_ACH

    def reset(self) -> None:
        """Reset the assumed ventilation state to natural-only (start of day)."""
        self._last_total_ach = NATURAL_VENT_ACH

    def estimate_occupancy(self, co2: float) -> float:
        """Back-solve the steady-state mass balance for the occupant count.

        Args:
            co2: Measured concentration [ppm].

        Returns:
            Estimated number of occupants, clamped at zero.
        """
        if co2 <= self.co2_outdoor:
            return 0.0
        flow_l_s = self._last_total_ach * self.design.volume_m3 / 3.6
        return max(0.0, flow_l_s * (co2 - self.co2_outdoor) / (1e6 * self.gen_l_s_person))

    def __call__(self, co2: float, dt: float = 1.0) -> float:
        """Return mechanical ventilation [ACH] for the current CO2 [ppm]."""
        people = self.estimate_occupancy(co2)
        required_l_s = self.per_person_l_s * people + RA_L_S_M2 * self.design.area_m2
        total = max(self.floor_ach, _l_s_to_ach(required_l_s, self.design.volume_m3))
        mech = discretise_ach(max(VENT_MIN, min(VENT_MAX, total - NATURAL_VENT_ACH)))
        self._last_total_ach = mech + NATURAL_VENT_ACH
        return mech

