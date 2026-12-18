"""Shared ventilation constants and utilities for all controllers.

Single source of truth for mechanical ventilation limits, physical
constants, and the discretisation function used to quantise continuous
ACH values to the grid expected by HVAC systems.
"""
from __future__ import annotations

# ── Mechanical ventilation grid ──────────────────────────────────────────────
VENT_MIN: float = 0.0
VENT_MAX: float = 4.0
VENT_STEP: float = 0.25
VENT_GRID: tuple[float, ...] = tuple(
    round(VENT_MIN + i * VENT_STEP, 2)
    for i in range(int((VENT_MAX - VENT_MIN) / VENT_STEP) + 1)
)

# ── Physical / environmental constants ───────────────────────────────────────
NATURAL_VENT_ACH: float = 0.35
CO2_OUTDOOR_PPM: float = 415.0
# CO2 generation per person [L/s] at 20 °C, 0.95 atm (from config_min_RL.json)
CO2_PER_PERSON_LS: float = 0.005 * (273.15 + 20.0) / 273.15 / 0.95

# ── CO2 limit vs operating target ────────────────────────────────────────────
# These are two different things and must never be the same number.
#
# CO2_SCORING_LIMIT is the threshold every KPI is measured against: exceedance
# is the hinge integral above it, and "% above limit" counts minutes past it.
# It belongs to the *evaluation*, not to any controller.
#
# CO2_OPERATING_TARGET is what every arm is told to track. A feedback controller
# tracking exactly the scoring threshold oscillates about it and accrues
# exceedance by construction, so scoring an arm against its own setpoint
# measures the margin it was denied rather than its control quality. Published
# precedent for the split: Liao et al. 2025 reward a 900 ppm target and score
# compliance at 1000 ppm -- the same 100 ppm margin adopted here.
#
# The margin is applied identically to PID, MPC, DCV and every LLM arm.
#
# DECISION (2026-09-16): the limit is EN 16798-1:2019 Category II, defined
# RELATIVE TO OUTDOOR (800 ppm above), not the former 800 ppm absolute. After the
# plant fix of 2026-09-16 an 800 ppm absolute limit was infeasible
# at VENT_MAX in the meeting rooms: even the clairvoyant ideal exceeded it 55 % of
# working minutes. The pre-fix plant delivered 0.469x generation, so its 800 ppm
# absolute was physically ~821 ppm above outdoor -- i.e. every protocol choice
# (VENT_MAX, room roster, margin) had been calibrated at Category II difficulty.
# Cat II restores that capacity difficulty on the correct plant, and gives the
# threshold a standard. See docs/protocol.md.
#
# MARGIN (same day): 215 ppm -> a 1000 ppm target. The old 100 ppm was 26 % of
# the 385 ppm outdoor-to-limit band; 100 ppm of the new 800 ppm band is only 12.5 %,
# and on the fixed plant it leaves even the clairvoyant ideal above the limit in
# 4.2 % / 2.4 % of meeting-room samples (pre-fix: 0.31 % / 0.13 %). 215 ppm (27 %)
# restores that floor (~0.4 % / 0.15 %) for ~28 % more ideal air, and 1000 ppm is the
# ASHRAE 2025 Position Document's own pairing with ~8 L/s per person (p. 7).
# The 800 ppm value is EN 16798-1's Category II value as quoted in the ASHRAE 2025
# Position Document (p. 6).
# ⚠️ Anchored to the CONFIGURED outdoor constant at import. An outdoor-drift run that
# patches CO2_OUTDOOR_PPM afterwards does not move the limit (see the outdoor-CO2 runs).
EN16798_CAT_II_ABOVE_OUTDOOR_PPM: float = 800.0
CO2_SCORING_LIMIT: float = CO2_OUTDOOR_PPM + EN16798_CAT_II_ABOVE_OUTDOOR_PPM
CO2_OPERATING_MARGIN: float = 215.0
CO2_OPERATING_TARGET: float = CO2_SCORING_LIMIT - CO2_OPERATING_MARGIN


def band_ppm(fraction: float) -> float:
    """Concentration at ``fraction`` of the controllable band, outdoor (0) -> target (1).

    Thresholds that sit *inside* the band (the Meta arm's default ladder, the Loop
    evaluator's over-ventilation floor) are expressed as a fraction of it, so they
    keep their meaning when the target moves instead of going stale as literals.
    """
    return CO2_OUTDOOR_PPM + fraction * (CO2_OPERATING_TARGET - CO2_OUTDOOR_PPM)


#: Below this, the Loop evaluator calls sustained ventilation wasteful. It was 550 ppm
#: at the old 700 ppm target, i.e. (550 - 415) / (700 - 415) = 47.4 % of the band, and
#: is kept as that fraction: 692.1 ppm at the 1000 ppm target. The 550 ppm value was
#: derived in development from an archived run that is not part of this release.
#: 🔴 PROVISIONAL: "150 ppm below target" would give 850 instead. Re-derive
#: empirically on post-fix seeded runs.
CO2_OVER_VENT_FLOOR: float = band_ppm((550.0 - 415.0) / (700.0 - 415.0))

#: Backwards-compatible alias for the scoring threshold. Prefer the explicit
#: CO2_SCORING_LIMIT / CO2_OPERATING_TARGET names -- at a call site, "limit"
#: alone does not say which of the two roles is meant.
CO2_LIMIT_DEFAULT: float = CO2_SCORING_LIMIT

# ── Control interval ─────────────────────────────────────────────────────────
# The interval at which every reported arm recomputes its action [minutes].
#
# This is a *protocol* constant, not a tuning knob. It is set by what an LLM arm
# can afford to call, and it is deliberately the harder control problem -- but it
# is also an INPUT TO THE CLASSICAL BASELINE'S GAINS: SIMC's half rule puts the
# sampling period into the effective delay as h/2, so both k_p and tau_i are
# functions of this number. See simventurebench.controllers.pid_controller.simc_pi_gains.
#
# ⚠️ The runners take their interval from ``protocol.config.TIMESTEP`` (``runners/pid_grid.py``
# from its own literal), not from this constant. All are 10 today. This is the one the
# gains are derived against; a runner that changes its timestep without changing
# this will silently mistune the baseline.
CONTROL_INTERVAL_MIN: float = 10.0

# ── Working hours (simulation minutes) ───────────────────────────────────────
WH_START: int = 480   # 08:00
WH_END: int = 1020    # 17:00


def discretise_ach(value: float) -> float:
    """Round to nearest VENT_STEP and clamp to [VENT_MIN, VENT_MAX]."""
    rounded = round(value / VENT_STEP) * VENT_STEP
    return max(VENT_MIN, min(VENT_MAX, round(rounded, 2)))
