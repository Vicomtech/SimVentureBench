"""KPI utilities for comparing CO₂ control and ventilation strategies.

Three families of metrics are provided:

  CO₂ quality
  -----------
  mean_co2_ppm          – mean CO₂ during working hours [ppm]
  max_co2_ppm           – peak CO₂ during working hours [ppm]
  exceedance_ppm_min    – ∑ max(0, CO₂ − limit) × Δt  [ppm·min]
                          (area above the limit curve, averaged over days)
  pct_time_above_limit  – fraction of working minutes with CO₂ > limit [%]
  co2_compliance_rate   – fraction of working minutes with CO₂ ≤ limit [%]
                          = 100 − pct_time_above_limit; higher is better

  Ventilation effort (energy proxy)
  ----------------------------------
  vent_ach_h            – ∑ mechanical ACH × Δt / 60  [ACH·h]
                          total "air changes" applied during working hours
  air_vol_m3            – vent_ach_h × room volume  [m³]
                          physical air volume displaced; requires room volumes

  Joint efficiency
  ----------------
  vent_efficiency       – exceedance_ppm_min / air_vol_m3  [ppm·min / m³]
                          CO₂ excess that remains per unit of ventilation work;
                          lower → strategy uses ventilation more effectively
                          NOTE: equals 0 when exceedance = 0 regardless of
                          ventilation volume; use compute_relative_savings()
                          for an interpretable energy comparison.

Confidence intervals
--------------------
Each KPI column is accompanied by a ``_ci95`` column with the 95 % CI
half-width (t_{n-1} × SEM).  Sample sizes differ by context:

  * Per-room table (``compute_kpis``):
      CI across n_days simulation days for that specific room.
  * Aggregated summary (``aggregate_kpis``):
      For each day the KPIs are first averaged across rooms; the CI is then
      computed across n_days of those daily cross-room means.
      This correctly uses n = n_days ≈ 100, not n = n_rooms = 4.

Additional utilities
--------------------
  compute_relative_savings  – % change vs ASHRAE baseline for each KPI
  compute_temporal_dynamics – response time, overshoot, settling time
  run_statistical_tests     – Kruskal-Wallis → Mann-Whitney U post-hoc

Statistical design note
-----------------------
**Runs under the shared seed list are paired.**  ``src/simventurebench/protocol/seeds.py`` gives every arm
the identical 100 occupancy realisations — day *i* is generated with ``SEEDS[i]``
in every runner — so day *i* is the *same day* under every controller and the
daily KPI vectors are matched observations.  Pass ``paired=True``:

  * omnibus      Friedman chi-square (k related samples)
  * post-hoc     Wilcoxon signed-rank + Holm-Bonferroni; paired t for reference
  * effect size  Cohen's d_z on the differences; matched-pairs rank-biserial r

The independent-groups family (Kruskal-Wallis / Mann-Whitney U / Welch t, Cohen's
d with pooled SD) is retained for results produced *before* the seed list existed,
where each arm really was a separate stochastic simulation.  It stays the default
only so those older analyses keep reproducing — it is **not** correct for anything
run under the current protocol, and it is the weaker test, since it pools the
large between-day occupancy variance into the error term instead of differencing
it out.

d and d_z are not interchangeable: for the same data d_z is generally the larger,
being scaled by the SD of the differences rather than the pooled SD.
"""
from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as _scipy_stats

from simventurebench.protocol.building import ROOM_DESIGN
from simventurebench.protocol.ventilation import CO2_SCORING_LIMIT, VENT_MAX, VENT_STEP, WH_START, WH_END


#: Room volumes from the archABM building model [m³] (area × height), via
#: :data:`simventurebench.protocol.building.ROOM_DESIGN`, which reads the building file.
ROOM_VOLUMES: dict[int, float] = {
    room: design.volume_m3 for room, design in ROOM_DESIGN.items()
}

# ── Derived-energy model: Li & Cai (2023) Eq. 19 ──────────────────────────────
#
#     E = q·(h_out − h_in)/COP + E_d·(q/q_d)²
#
# ⚠️ Read the two caveats before quoting ``energy_kwh`` as an energy result.
#
# 1. **The thermal term carries no ranking information.** It is linear in q, and
#    ``air_vol_m3`` is exactly ∑q·Δt, so on that term alone ``energy_kwh`` is
#    ``air_vol_m3`` in different units. Only the fan term is new: it is convex,
#    so it charges bursty high-flow more than the same air delivered steadily.
#    Any *ordering* difference between the two columns comes from the fan term.
# 2. **The enthalpy difference is Singapore's, not ours.** h_in/h_out are Li &
#    Cai's annual means (24 °C/50 % RH indoor, 28 °C/84 % RH outdoor). Our
#    building has no climate file, so this is a derived proxy under a *stated
#    foreign climate*, not a measurement. It is comparable across our arms
#    because they all pay the same coefficient; it is not comparable to a kWh
#    figure from any other building.
LI_CAI_COP: float = 2.5
LI_CAI_H_IN_KJ_KG: float = 48.7       #: 24 °C, 50 % RH
LI_CAI_H_OUT_KJ_KG: float = 79.3      #: 28 °C, 84 % RH (Singapore annual means)
#: Fan power at design flow, from their library datasheet: 11 kW at 7800 m³/h.
LI_CAI_FAN_KW_PER_M3H: float = 11.0 / 7800.0
#: q_d = 1.2 × the required design ventilation rate (their sizing rule).
LI_CAI_DESIGN_MARGIN: float = 1.2
#: Mechanical rate the fan is sized for [ACH]: the actuator's maximum, which every arm may
#: command, so q_d = 1.2 × 4 ACH × V. Until 2026-12-02 it was the mechanical Standard 62.1
#: flow of the fixed-rate arm. Holding the target needs more air than that, so the fan ran
#: at up to 2.6× its design flow in the meeting rooms: 2.7 Wh per m³ for PID-Derived, an
#: effective specific fan power of 9.7 kW per m³/s, twice the 5.1 of Li & Cai's own fan.
FAN_DESIGN_ACH: float = VENT_MAX
#: Printed as a square in Eq. 19. Fan affinity laws give a cube; we reproduce
#: what is published and flag the discrepancy rather than silently "fixing" it.
LI_CAI_FAN_EXPONENT: float = 2.0
#: Dry-air density used to turn our volumetric flow into Eq. 19's mass flow.
AIR_DENSITY_KG_M3: float = 1.2

#: Pistochini et al. (2023) §2.5 binning half-width [ppm]. Their justification:
#: "a difference of less than 75 ppm from the CO2 setpoint equates to being
#: within 15 % of the target ventilation rate" (p. 7).
PISTOCHINI_BIN_PPM: float = 75.0

#: A commanded change smaller than half a grid step cannot move a real actuator,
#: so it is not counted as a switch. This keeps ``switch_count`` meaningful for
#: the continuous ``occupancy_aware`` arm, which changes its output at every step.
#: ``actuator_travel_ach`` is unaffected -- it integrates every change.
SWITCH_TOL_ACH: float = VENT_STEP / 2


# Ordered list of base KPI columns (no _ci95 suffixes).
#
# Four families. ``_KPI_HEADLINE`` (the first) is what the plot helpers draw by
# default -- the others are reported in tables and passed explicitly, because a
# 19-panel default figure is unreadable.
_KPI_HEADLINE: list[str] = [
    "mean_co2_ppm",
    "max_co2_ppm",
    "exceedance_ppm_min",
    "pct_time_above_limit",
    "co2_compliance_rate",
    "vent_ach_h",
    "air_vol_m3",
    "vent_efficiency",
]

# Occupancy-gated companions. These are *reported*,
# never optimised against: no arm in this study has an occupancy sensor, and the
# paper's premise is that a deployed one would not either. Every occupancy figure
# an arm sees is expected/predicted, so gating the score would grade controllers
# on a signal they cannot have. compute_daily_kpis -- which builds the nightly
# reflection facts for the LLM arms -- is deliberately left ungated.
_KPI_COLS_OCCUPIED: list[str] = [
    "mean_co2_occ_ppm",
    "max_co2_occ_ppm",
    "exceedance_occ_ppm_min",
    "pct_time_above_limit_occ",
    "co2_compliance_rate_occ",
]

# Actuator and derived-energy metrics.
_KPI_COLS_EXTENDED: list[str] = [
    "energy_kwh",
    "actuator_travel_ach",
    "switch_count",
]

# Pistochini's three-way time binning. Present only when
# compute_kpis is given an ``ideal_co2`` reference to bin against.
_KPI_COLS_BINNED: list[str] = [
    "pct_at_target",
    "pct_over_ventilated",
    "pct_under_ventilated",
]

_KPI_COLS: list[str] = (
    _KPI_HEADLINE + _KPI_COLS_OCCUPIED + _KPI_COLS_EXTENDED + _KPI_COLS_BINNED
)

_KPI_META: dict[str, tuple[str, str]] = {
    "mean_co2_ppm":         (r"Mean CO$_2$ [ppm]",                    "ppm"),
    "max_co2_ppm":          (r"Peak CO$_2$ [ppm]",                    "ppm"),
    "exceedance_ppm_min":   (r"CO$_2$ exceedance [ppm·min]",          "ppm·min"),
    "pct_time_above_limit": ("Time above limit [%]",                   "%"),
    "co2_compliance_rate":  (r"CO$_2$ compliance rate [%]",            "%"),
    "vent_ach_h":           ("Ventilation effort [ACH·h]",             "ACH·h"),
    "air_vol_m3":           (r"Air volume moved [m$^3$]",              r"m$^3$"),
    "vent_efficiency":      (r"Ventilation efficiency" + "\n" + r"[ppm·min / m$^3$]", r"ppm·min/m$^3$"),
    # Occupancy-gated companions.
    "mean_co2_occ_ppm":         (r"Mean CO$_2$, occupied [ppm]",           "ppm"),
    "max_co2_occ_ppm":          (r"Peak CO$_2$, occupied [ppm]",           "ppm"),
    "exceedance_occ_ppm_min":   (r"CO$_2$ exceedance, occupied" + "\n" + r"[ppm·min]", "ppm·min"),
    "pct_time_above_limit_occ": ("Time above limit,\noccupied [%]",        "%"),
    "co2_compliance_rate_occ":  (r"CO$_2$ compliance rate," + "\n" + "occupied [%]", "%"),
    # Actuator and derived energy.
    "energy_kwh":               ("Derived energy\n(Li & Cai Eq. 19) [kWh]", "kWh"),
    "actuator_travel_ach":      (r"Actuator travel $\sum|\Delta u|$ [ACH]", "ACH"),
    "switch_count":             ("Actuator switches [count]",              "count"),
    # Pistochini binning.
    "pct_at_target":            ("At target ventilation\n(±75 ppm) [%]",   "%"),
    "pct_over_ventilated":      ("Over-ventilated [%]",                    "%"),
    "pct_under_ventilated":     ("Under-ventilated [%]",                   "%"),
}

# Format strings: (mean_fmt, ci_fmt) — bare format specs (no surrounding braces).
_FMT: dict[str, tuple[str, str]] = {
    "mean_co2_ppm":         (".1f", ".1f"),
    "max_co2_ppm":          (".1f", ".1f"),
    "exceedance_ppm_min":   (".0f", ".0f"),
    "pct_time_above_limit": (".2f", ".2f"),
    "co2_compliance_rate":  (".2f", ".2f"),
    "vent_ach_h":           (".3f", ".3f"),
    "air_vol_m3":           (".1f", ".1f"),
    "vent_efficiency":      (".4f", ".4f"),
    "mean_co2_occ_ppm":         (".1f", ".1f"),
    "max_co2_occ_ppm":          (".1f", ".1f"),
    "exceedance_occ_ppm_min":   (".0f", ".0f"),
    "pct_time_above_limit_occ": (".2f", ".2f"),
    "co2_compliance_rate_occ":  (".2f", ".2f"),
    "energy_kwh":               (".2f", ".2f"),
    "actuator_travel_ach":      (".2f", ".2f"),
    "switch_count":             (".1f", ".1f"),
    "pct_at_target":            (".1f", ".1f"),
    "pct_over_ventilated":      (".1f", ".1f"),
    "pct_under_ventilated":     (".1f", ".1f"),
}

# Number of decimal places used for rounding stored values.
_ROUND: dict[str, int] = {
    "mean_co2_ppm":         1,
    "max_co2_ppm":          1,
    "exceedance_ppm_min":   1,
    "pct_time_above_limit": 2,
    "co2_compliance_rate":  2,
    "vent_ach_h":           3,
    "air_vol_m3":           1,
    "vent_efficiency":      4,
    "mean_co2_occ_ppm":         1,
    "max_co2_occ_ppm":          1,
    "exceedance_occ_ppm_min":   1,
    "pct_time_above_limit_occ": 2,
    "co2_compliance_rate_occ":  2,
    "energy_kwh":               2,
    "actuator_travel_ach":      2,
    "switch_count":             1,
    "pct_at_target":            1,
    "pct_over_ventilated":      1,
    "pct_under_ventilated":     1,
}

# KPIs where lower is better (used for Pareto front, colouring).
#
# pct_over_ventilated and pct_under_ventilated are both failures, so both are
# "lower is better"; pct_at_target is the success bin. Pistochini's own caution
# applies to actuator_travel_ach and switch_count: less movement "can be ... in
# exchange for reduced CO2 control" (p. 8), so neither is a one-sided good.
# They are listed here for consistent colouring, not as quality scores.
_KPI_LOWER_IS_BETTER: set[str] = {
    "mean_co2_ppm", "max_co2_ppm", "exceedance_ppm_min",
    "pct_time_above_limit", "vent_ach_h", "air_vol_m3", "vent_efficiency",
    "mean_co2_occ_ppm", "max_co2_occ_ppm", "exceedance_occ_ppm_min",
    "pct_time_above_limit_occ",
    "energy_kwh", "actuator_travel_ach", "switch_count",
    "pct_over_ventilated", "pct_under_ventilated",
}
# KPIs where higher is better.
_KPI_HIGHER_IS_BETTER: set[str] = {
    "co2_compliance_rate", "co2_compliance_rate_occ", "pct_at_target",
}


# ── Internal helpers ───────────────────────────────────────────────────────────

def _ci95(arr: np.ndarray) -> tuple[float, float]:
    """Return (mean, 95 % CI half-width) of a 1-D array, ignoring NaNs.

    Uses the t-distribution with n-1 degrees of freedom, which is correct for
    any sample size and converges to z = 1.96 as n → ∞.
    """
    vals = arr[~np.isnan(arr)]
    n = len(vals)
    if n == 0:
        return np.nan, np.nan
    mean = float(vals.mean())
    if n == 1:
        return mean, 0.0
    t_crit = float(_scipy_stats.t.ppf(0.975, df=n - 1))
    ci = t_crit * float(vals.std(ddof=1)) / np.sqrt(n)
    return mean, ci


def _holm(pvals: list[float], alpha: float) -> tuple[list[bool], list[float]]:
    """Holm-Bonferroni correction over a family of p-values."""
    try:
        from statsmodels.stats.multitest import multipletests
    except ImportError as exc:
        raise ImportError(
            "statsmodels is required for statistical tests: pip install statsmodels"
        ) from exc
    if not pvals:
        return [], []
    reject, p_corr, _, _ = multipletests(pvals, alpha=alpha, method="holm")
    return list(reject), [round(float(p), 6) for p in p_corr]


def _stars(p: float) -> str:
    """Conventional significance stars for a corrected p-value."""
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


def _d_size(d: float) -> str:
    """Cohen (1988) conventional benchmarks for |d|."""
    ad = abs(d)
    if ad < 0.2:  return "negligible"
    if ad < 0.5:  return "small"
    if ad < 0.8:  return "medium"
    return "large"


def energy_kwh_per_step(
    ach: np.ndarray,
    volume_m3: float,
    design_ach: float,
    dt_h: float,
    fan_exponent: float = LI_CAI_FAN_EXPONENT,
) -> np.ndarray:
    """Derived HVAC energy per timestep, Li & Cai (2023) Eq. 19.

    ``E = q·(h_out − h_in)/COP + E_d·(q/q_d)^2`` — a conditioning term linear in
    flow plus a fan term quadratic in flow. See the ``LI_CAI_*`` constants for the
    two caveats that govern how this column may be quoted: the thermal term is a
    rescaling of ``air_vol_m3`` and adds no ranking information, and the enthalpy
    difference is Singapore's.

    ``q`` is our *mechanical* flow only, matching ``air_vol_m3``; natural
    infiltration costs no fan power and is not conditioned by the plant.

    Args:
        ach:        Mechanical ventilation settings [ACH], any shape.
        volume_m3:  Room volume [m³].
        design_ach: **Mechanical** design ventilation rate [ACH]; ``q_d`` is
                    ``LI_CAI_DESIGN_MARGIN`` times this. It must be mechanical, not
                    the ASHRAE 62.1 *total*: a fan moves no infiltration, and ``ach``
                    above is mechanical too, so mixing the two makes ``q/q_d``
                    incomparable across rooms — an arm delivering exactly its design
                    flow would read 0.54–0.67 of capacity instead of 1/1.2 = 0.833
                    everywhere. Non-positive disables the fan term (an unsized room
                    has no datasheet to scale from).
        dt_h:       Step duration [hours].
        fan_exponent: Exponent of ``q/q_d`` in the fan term; the published 2 by
                    default, 3 (affinity laws) for the energy split's sensitivity.

    Returns:
        Energy per step [kWh], same shape as ``ach``.
    """
    q_m3_h = np.asarray(ach, dtype=float) * volume_m3
    mass_kg_s = q_m3_h / 3600.0 * AIR_DENSITY_KG_M3
    thermal_kw = mass_kg_s * (LI_CAI_H_OUT_KJ_KG - LI_CAI_H_IN_KJ_KG) / LI_CAI_COP

    q_d = LI_CAI_DESIGN_MARGIN * design_ach * volume_m3
    if q_d > 0:
        e_d_kw = LI_CAI_FAN_KW_PER_M3H * q_d
        fan_kw = e_d_kw * (q_m3_h / q_d) ** fan_exponent
    else:
        fan_kw = np.zeros_like(q_m3_h)

    return (thermal_kw + fan_kw) * dt_h


def _core_kpis(
    co2_wh: np.ndarray,
    actions_wh: np.ndarray,
    volume: float,
    co2_limit: float,
    timestep: int,
) -> dict[str, np.ndarray]:
    """The eight headline KPIs, one value per day.

    ``vent_efficiency`` is NaN rather than infinite when no air was moved: an arm
    that ventilated nothing has no efficiency, and 0/0 is not 0.
    """
    exc = np.clip(co2_wh - co2_limit, 0, None).sum(axis=1) * timestep
    pct = (co2_wh > co2_limit).mean(axis=1) * 100
    vent = actions_wh.sum(axis=1) * timestep / 60
    air_vol = vent * volume
    with np.errstate(invalid="ignore", divide="ignore"):
        eff = np.where(air_vol > 0, exc / air_vol, np.nan)
    return {
        "mean_co2_ppm":         co2_wh.mean(axis=1),
        "max_co2_ppm":          co2_wh.max(axis=1),
        "exceedance_ppm_min":   exc,
        "pct_time_above_limit": pct,
        "co2_compliance_rate":  100.0 - pct,
        "vent_ach_h":           vent,
        "air_vol_m3":           air_vol,
        "vent_efficiency":      eff,
    }


def _occupied_mask(
    people_df: pd.DataFrame,
    room: int,
    days: list,
    wh_cols: list[int],
) -> np.ndarray | None:
    """Boolean (n_days, n_minutes) mask of timesteps with at least one occupant.

    Returns None when the run carries no usable occupancy trace for this room, in
    which case the gated columns are omitted rather than silently reported as if
    the room were empty all day.
    """
    if people_df is None or room not in people_df.index.get_level_values("room"):
        return None
    people_room = people_df.xs(room, level="room").astype(float)
    people_wh = people_room.reindex(index=days, columns=wh_cols).values
    return people_wh > 0


def _gated_co2_kpis(
    co2_wh: np.ndarray,
    occ: np.ndarray | None,
    co2_limit: float,
    timestep: int,
) -> dict[str, np.ndarray]:
    """Occupancy-gated CO₂ quality KPIs.

    Each metric is restricted to timesteps with an occupant present. A day with
    no occupied working minute yields NaN rather than 0 -- there is no CO₂ anyone
    breathed on such a day, and ``_ci95`` drops NaNs from the across-day mean.

    ``mean_co2_occ_ppm`` doubles as Li & Cai's AVG_CO₂-over-occupied-periods.
    """
    if occ is None:
        return {}

    n_occ = occ.sum(axis=1)
    has_occ = n_occ > 0
    safe_n = np.maximum(n_occ, 1)

    occ_sum = np.where(occ, co2_wh, 0.0).sum(axis=1)
    mean_occ = np.where(has_occ, occ_sum / safe_n, np.nan)
    # -inf as the identity for max, so an all-unoccupied row cannot win.
    max_occ = np.where(has_occ, np.where(occ, co2_wh, -np.inf).max(axis=1), np.nan)

    exc = np.where(occ, np.clip(co2_wh - co2_limit, 0, None), 0.0).sum(axis=1) * timestep
    exc_occ = np.where(has_occ, exc, np.nan)

    above = (occ & (co2_wh > co2_limit)).sum(axis=1)
    pct_occ = np.where(has_occ, above / safe_n * 100.0, np.nan)

    return {
        "mean_co2_occ_ppm":         mean_occ,
        "max_co2_occ_ppm":          max_occ,
        "exceedance_occ_ppm_min":   exc_occ,
        "pct_time_above_limit_occ": pct_occ,
        "co2_compliance_rate_occ":  100.0 - pct_occ,
    }


def _actuator_kpis(actions_wh: np.ndarray) -> dict[str, np.ndarray]:
    """Actuator travel ∑|Δu| and switch count per day (Pistochini Eq. 6).

    🔴 Report ``actuator_travel_ach`` in absolute terms, **not** as a ratio to the
    clairvoyant arm. Pistochini's damper is continuous and so is our ideal, but
    our arms sit on the 0.25 ACH grid, so the ideal has the *highest* travel of
    any arm here (every arm 0.05–0.58×) -- the inverse of his 0.7–3×. As a ratio
    it would read "every controller is gentler than optimal", which is an artifact
    of the discretisation.
    """
    if actions_wh.shape[1] < 2:
        n = actions_wh.shape[0]
        return {"actuator_travel_ach": np.zeros(n), "switch_count": np.zeros(n)}
    du = np.abs(np.diff(actions_wh, axis=1))
    return {
        "actuator_travel_ach": du.sum(axis=1),
        "switch_count":        (du > SWITCH_TOL_ACH).sum(axis=1).astype(float),
    }


def _energy_kpi(
    actions_wh: np.ndarray,
    room: int,
    volume: float,
    timestep: int,
    design_ach: dict[int, float] | None,
) -> np.ndarray:
    """Per-day derived energy [kWh] via :func:`energy_kwh_per_step`."""
    if np.isnan(volume):
        return np.full(actions_wh.shape[0], np.nan)
    if design_ach is not None:
        design = design_ach.get(room, 0.0)
    else:
        design = FAN_DESIGN_ACH
    return energy_kwh_per_step(actions_wh, volume, design, timestep / 60.0).sum(axis=1)


def _binned_kpis(
    co2_wh: np.ndarray,
    ideal_co2: pd.DataFrame | None,
    room: int,
    days: list,
    wh_cols: list[int],
) -> dict[str, np.ndarray]:
    """Pistochini's three-way time binning against the clairvoyant ideal.

    Each timestep falls in exactly one bin: at target (|ΔCO₂| ≤ 75 ppm),
    over-ventilated (CO₂ more than 75 ppm *below* ideal — less CO₂ means more air
    was moved than necessary), or under-ventilated (more than 75 ppm above).

    Percentages are of the timesteps where the ideal is available, so a partially
    aligned reference reports honestly instead of diluting toward zero.
    """
    if ideal_co2 is None or room not in ideal_co2.index.get_level_values("room"):
        return {}

    ideal_room = ideal_co2.xs(room, level="room").astype(float)
    ideal_wh = ideal_room.reindex(index=days, columns=wh_cols).values
    delta = co2_wh - ideal_wh

    valid = ~np.isnan(delta)
    n_valid = valid.sum(axis=1)
    has_ref = n_valid > 0
    safe_n = np.maximum(n_valid, 1)

    def _pct(mask: np.ndarray) -> np.ndarray:
        return np.where(has_ref, (mask & valid).sum(axis=1) / safe_n * 100.0, np.nan)

    with np.errstate(invalid="ignore"):
        at    = np.abs(delta) <= PISTOCHINI_BIN_PPM
        over  = delta < -PISTOCHINI_BIN_PPM
        under = delta > PISTOCHINI_BIN_PPM

    return {
        "pct_at_target":        _pct(at),
        "pct_over_ventilated":  _pct(over),
        "pct_under_ventilated": _pct(under),
    }


# ── Core computation ───────────────────────────────────────────────────────────

def compute_kpis(
    runs: dict,
    room_volumes: dict[int, float] | None = None,
    wh_start: int = WH_START,
    wh_end: int = WH_END,
    co2_limit: float = CO2_SCORING_LIMIT,
    ideal_co2: pd.DataFrame | None = None,
    design_ach: dict[int, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute CO₂ quality, ventilation effort and actuator KPIs per run × room.

    KPIs are computed per simulation day and then summarised as
    mean ± 95 % CI (t_{n_days−1} × SEM) across days for each room.

    Four families of column are produced (see ``_KPI_HEADLINE``,
    ``_KPI_COLS_OCCUPIED``, ``_KPI_COLS_EXTENDED``, ``_KPI_COLS_BINNED``). The
    occupancy-gated family is *reported beside* the ungated one, never instead of
    it: no arm in this study reads a live occupancy sensor, so gating the score
    would grade controllers on a signal they do not have. The binned family
    appears only when ``ideal_co2`` is supplied.

    Args:
        runs:         dict  label → (co2_df, actions_df, people_df).
                      DataFrames have MultiIndex (room, day) × minute columns.
        room_volumes: dict  room_id → volume [m³].  Defaults to ROOM_VOLUMES.
        wh_start:     Working hours start minute (default 480 = 08:00).
        wh_end:       Working hours end minute   (default 1020 = 17:00).
        co2_limit:    Exceedance threshold [ppm] (default CO2_SCORING_LIMIT).
        ideal_co2:    CO₂ trace of the clairvoyant reference arm, same
                      (room, day) × minute shape as each run's ``co2_df`` — pass
                      ``runs["occupancy_aware"][0]``. Enables Pistochini's ±75 ppm
                      three-way binning. Valid only because every arm is run under
                      the shared seed list (:mod:`simventurebench.protocol.seeds`) and therefore sees
                      the identical occupancy realisation on each day; binning an
                      arm against an ideal from a *different* occupancy trace is
                      meaningless. None (default) omits the three bin columns.
        design_ach:   dict  room_id → **mechanical** design ventilation rate [ACH],
                      for sizing Eq. 19's fan term. Defaults to :data:`FAN_DESIGN_ACH`,
                      the maximum mechanical rate, in every room. See
                      :func:`energy_kwh_per_step`.

    Returns:
        per_room_df:
            DataFrame indexed by (run, room) with KPI mean columns and their
            ``_ci95`` companions (CI across days for that room).
        daily_df:
            DataFrame indexed by (run, room, day) with raw per-day KPI values
            (no CI).  Pass to ``aggregate_kpis()`` for proper cross-day CI
            in the aggregated summary.
    """
    if room_volumes is None:
        room_volumes = ROOM_VOLUMES

    daily_records: list[dict] = []

    for label, (co2_df, actions_df, people_df) in runs.items():
        rooms = co2_df.index.get_level_values("room").unique()
        for room in rooms:
            co2_room     = co2_df.xs(room, level="room").astype(float)
            actions_room = actions_df.xs(room, level="room").astype(float)

            wh_cols  = [c for c in co2_room.columns if wh_start <= c <= wh_end]
            timestep = (wh_cols[1] - wh_cols[0]) if len(wh_cols) > 1 else 1

            co2_wh     = co2_room[wh_cols].values        # (n_days, n_minutes)
            actions_wh = actions_room[wh_cols].values
            days       = co2_room.index.tolist()

            vol = room_volumes.get(room, np.nan)
            occ = _occupied_mask(people_df, room, days, wh_cols)

            per_day = {
                **_core_kpis(co2_wh, actions_wh, vol, co2_limit, timestep),
                **_gated_co2_kpis(co2_wh, occ, co2_limit, timestep),
                **_actuator_kpis(actions_wh),
                "energy_kwh": _energy_kpi(actions_wh, room, vol, timestep, design_ach),
                **_binned_kpis(co2_wh, ideal_co2, room, days, wh_cols),
            }

            for i, day in enumerate(days):
                daily_records.append(
                    {"run": label, "room": room, "day": day}
                    | {col: vals[i] for col, vals in per_day.items()}
                )

    daily_df = pd.DataFrame(daily_records).set_index(["run", "room", "day"])

    # ── Per-room summary: mean ± CI across days ────────────────────────────────
    per_room_records: list[dict] = []
    for (run, room), group in daily_df.groupby(level=["run", "room"]):
        row: dict = {"run": run, "room": room}
        for col in _KPI_COLS:
            if col in group.columns:
                m, ci = _ci95(group[col].values)
                row[col]           = m
                row[col + "_ci95"] = ci
        per_room_records.append(row)

    per_room_df = pd.DataFrame(per_room_records).set_index(["run", "room"])

    return per_room_df, daily_df


def aggregate_kpis(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-day per-room KPIs to per-run summaries.

    For each day the KPIs are averaged across all rooms to produce a single
    daily cross-room mean.  The 95 % CI is then computed across those n_days
    daily means using the t-distribution (n = n_days ≈ 100, not n_rooms = 4).

    Args:
        daily_df: The ``daily_df`` returned by ``compute_kpis()`` —
                  must have a three-level (run, room, day) MultiIndex and
                  raw (no-CI) KPI columns.

    Returns:
        DataFrame indexed by run with KPI mean columns + ``_ci95`` companions.
    """
    kpi_cols   = [c for c in _KPI_COLS if c in daily_df.columns]
    run_order  = list(daily_df.index.get_level_values("run").unique())
    records: dict[str, dict] = {}

    for run in run_order:
        run_data = daily_df.xs(run, level="run")
        # Daily cross-room mean (one value per day, averaged across rooms).
        daily_means = run_data.groupby(level="day")[kpi_cols].mean()

        row: dict = {}
        for col in kpi_cols:
            m, ci = _ci95(daily_means[col].values)
            row[col]           = m
            row[col + "_ci95"] = ci
        records[run] = row

    agg = pd.DataFrame(records).T
    agg.index.name = "run"
    return agg.loc[run_order]


# ── Single-day KPIs ──────────────────────────────────────────────────────────

def compute_daily_kpis(
    co2_wh: np.ndarray,
    ach_wh: np.ndarray,
    timestep: int,
    room_volume: float,
    co2_limit: float = CO2_SCORING_LIMIT,
) -> dict[str, float]:
    """Compute the eight KPIs for a single day of one room.

    A lightweight per-day counterpart to ``compute_kpis`` (which summarises
    across days for many runs). Used by the adaptive / lesson-loop runners for
    convergence checks and as the deterministic facts fed to the reflector.

    Args:
        co2_wh:      Working-hours CO₂ readings [ppm], 1-D array.
        ach_wh:      Working-hours mechanical ACH settings, 1-D array.
        timestep:    Minutes between consecutive readings.
        room_volume: Room volume [m³] (for air volume / efficiency).
        co2_limit:   Exceedance threshold [ppm] (default CO2_SCORING_LIMIT).

    Returns:
        Dict with keys: mean_co2_ppm, max_co2_ppm, exceedance_ppm_min,
        pct_time_above_limit, co2_compliance_rate, vent_ach_h, air_vol_m3,
        vent_efficiency.
    """
    co2_wh = np.asarray(co2_wh, dtype=float)
    ach_wh = np.asarray(ach_wh, dtype=float)

    mean_co2 = float(co2_wh.mean())
    max_co2 = float(co2_wh.max())
    exceedance = float(np.clip(co2_wh - co2_limit, 0, None).sum() * timestep)
    pct_above = float((co2_wh > co2_limit).mean() * 100)
    compliance = 100.0 - pct_above
    vent_ach_h = float(ach_wh.sum() * timestep / 60)
    air_vol = vent_ach_h * room_volume
    efficiency = float(exceedance / air_vol) if air_vol > 0 else float("nan")

    return {
        "mean_co2_ppm":         round(mean_co2, 1),
        "max_co2_ppm":          round(max_co2, 1),
        "exceedance_ppm_min":   round(exceedance, 1),
        "pct_time_above_limit": round(pct_above, 2),
        "co2_compliance_rate":  round(compliance, 2),
        "vent_ach_h":           round(vent_ach_h, 3),
        "air_vol_m3":           round(air_vol, 1),
        "vent_efficiency":      round(efficiency, 4) if not np.isnan(efficiency) else efficiency,
    }


# ── Relative savings ───────────────────────────────────────────────────────────

def compute_relative_savings(
    agg_df: pd.DataFrame,
    baseline_label: str = "ASHRAE Open Loop",
    kpis: list[str] | None = None,
) -> pd.DataFrame:
    """Compute % change relative to a baseline run for each KPI.

    For metrics where lower is better (CO₂ exceedance, ventilation):
        savings = (baseline − strategy) / |baseline| × 100
        positive values → improvement over baseline.

    For metrics where higher is better (co2_compliance_rate):
        savings = (strategy − baseline) / |baseline| × 100
        positive values → improvement over baseline.

    Args:
        agg_df:         Output of ``aggregate_kpis()``, indexed by run.
        baseline_label: Index label of the reference run.
        kpis:           KPI columns to include. Defaults to all present.

    Returns:
        DataFrame indexed by run with ``%_change_vs_baseline`` columns,
        a ``direction`` row indicating sign convention, and an
        ``interpretation`` column (positive = better / worse).
    """
    if baseline_label not in agg_df.index:
        raise ValueError(
            f"Baseline '{baseline_label}' not found in index: {agg_df.index.tolist()}"
        )

    if kpis is None:
        kpis = [c for c in _KPI_COLS if c in agg_df.columns]

    base = agg_df.loc[baseline_label, kpis].astype(float)
    records = {}

    for run in agg_df.index:
        row = agg_df.loc[run, kpis].astype(float)
        pct = {}
        for col in kpis:
            b = base[col]
            v = row[col]
            if np.isnan(b) or np.isnan(v) or b == 0:
                pct[col] = np.nan
            elif col in _KPI_HIGHER_IS_BETTER:
                pct[col] = (v - b) / abs(b) * 100.0
            else:
                pct[col] = (b - v) / abs(b) * 100.0
        records[run] = pct

    result = pd.DataFrame(records).T
    result.index.name = "run"
    result = result.loc[agg_df.index]
    result = result.round(1)
    return result


# ── Temporal dynamics ─────────────────────────────────────────────────────────

def compute_temporal_dynamics(
    runs: dict,
    wh_start: int = 480,
    wh_end: int = 1020,
    co2_limit: float = CO2_SCORING_LIMIT,
    occ_rise_threshold: int = 1,
    vent_rise_threshold: float = 0.1,
    response_window_min: int = 30,
) -> pd.DataFrame:
    """Compute temporal dynamics KPIs from raw minute-resolution time series.

    Three metrics per (run, room, day):

    * **response_time_min**: For each occupancy-increase event (people count
      rises by ≥ ``occ_rise_threshold``), measure how many minutes until
      mechanical ventilation increases by ≥ ``vent_rise_threshold`` ACH within
      ``response_window_min`` minutes.  NaN when the controller never responds.

    * **co2_overshoot_ppm**: Mean peak CO₂ above ``co2_limit`` across all
      exceedance episodes in the day.  An episode starts when CO₂ crosses the
      limit and ends when it returns below.  0.0 when no exceedance occurs.

    * **settling_time_min**: Mean duration [min] of exceedance episodes.
      0.0 when no exceedance occurs.

    Args:
        runs:                   dict  label → (co2_df, actions_df, people_df).
        wh_start:               Working hours start minute.
        wh_end:                 Working hours end minute.
        co2_limit:              CO₂ exceedance threshold [ppm].
        occ_rise_threshold:     Minimum occupancy step to count as an event.
        vent_rise_threshold:    Minimum ACH increase to count as a response.
        response_window_min:    Look-ahead window [min] for ventilation response.

    Returns:
        DataFrame indexed by (run, room, day) with columns
        ``response_time_min``, ``co2_overshoot_ppm``, ``settling_time_min``.
    """
    records: list[dict] = []

    for label, (co2_df, actions_df, people_df) in runs.items():
        rooms = co2_df.index.get_level_values("room").unique()
        for room in rooms:
            co2_room     = co2_df.xs(room, level="room").astype(float)
            actions_room = actions_df.xs(room, level="room").astype(float)
            people_room  = people_df.xs(room, level="room").astype(float)

            wh_cols = sorted([c for c in co2_room.columns if wh_start <= c <= wh_end])
            if len(wh_cols) < 2:
                continue

            for day in co2_room.index:
                co2_day     = co2_room.loc[day, wh_cols].values.astype(float)
                actions_day = actions_room.loc[day, wh_cols].values.astype(float)
                people_day  = people_room.loc[day, wh_cols].values.astype(float)
                n = len(co2_day)

                # ── Response time ──────────────────────────────────────────
                occ_diff = np.diff(people_day, prepend=people_day[0])
                rise_events = np.where(occ_diff >= occ_rise_threshold)[0]

                response_times: list[float] = []
                for t_evt in rise_events:
                    t_end = min(t_evt + response_window_min, n - 1)
                    vent_before = actions_day[t_evt]
                    window = actions_day[t_evt + 1: t_end + 1]
                    deltas = window - vent_before
                    responded = np.where(deltas >= vent_rise_threshold)[0]
                    if responded.size > 0:
                        response_times.append(float(responded[0] + 1))
                    else:
                        response_times.append(np.nan)

                mean_response = float(np.nanmean(response_times)) if response_times else np.nan

                # ── Exceedance episodes ────────────────────────────────────
                above = (co2_day > co2_limit).astype(int)
                transitions = np.diff(above, prepend=0, append=0)
                starts = np.where(transitions == 1)[0]
                ends   = np.where(transitions == -1)[0]

                overshoots: list[float] = []
                settling_times: list[float] = []
                for s, e in zip(starts, ends):
                    episode = co2_day[s:e]
                    overshoots.append(float(episode.max() - co2_limit))
                    settling_times.append(float(e - s))

                mean_overshoot    = float(np.mean(overshoots))    if overshoots    else 0.0
                mean_settling     = float(np.mean(settling_times)) if settling_times else 0.0

                records.append({
                    "run":               label,
                    "room":              room,
                    "day":               day,
                    "response_time_min": mean_response,
                    "co2_overshoot_ppm": mean_overshoot,
                    "settling_time_min": mean_settling,
                })

    df = pd.DataFrame(records).set_index(["run", "room", "day"])
    return df


# ── Statistical tests ─────────────────────────────────────────────────────────

def run_statistical_tests(
    daily_df: pd.DataFrame,
    kpi_col: str,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Run a full statistical comparison pipeline for one KPI across runs.

    For runs on independent random seeds, whose daily KPI values across
    strategies are independent samples (not paired); runs under the shared
    seed list are paired (see the module's design note).  The pipeline
    uses the independent-groups test family throughout.

    Pipeline:
    1. Build per-run sample vectors: daily cross-room means for each run.
    2. Omnibus: Kruskal-Wallis H test (non-parametric, k independent groups).
    3. Post-hoc pairwise: Mann-Whitney U with Holm-Bonferroni correction.
       Welch's t-test is also reported for reference.
    4. Effect sizes:
       - Cohen's d for independent groups — using pooled SD
         (Lakens, 2013, *Frontiers in Psychology*).  Reported for
         interpretability alongside conventional benchmarks (Cohen, 1988):
         |d| < 0.2 negligible, 0.2–0.5 small, 0.5–0.8 medium, > 0.8 large.
       - Rank-biserial correlation r = 1 − 2U/(n₁·n₂), the non-parametric
         effect size naturally associated with Mann-Whitney U.

    Args:
        daily_df: Output of ``compute_kpis()`` daily_df — index (run, room, day).
        kpi_col:  KPI column name to test.
        alpha:    Significance level.

    Returns:
        dict with keys:
          ``kpi``            – column name
          ``n_per_group``    – dict mapping run label → sample size
          ``omnibus``        – dict (test, statistic, p_value, significant)
          ``posthoc``        – DataFrame with pairwise results
          ``sig_matrix``     – square DataFrame of significance stars
          ``runs``           – ordered list of run labels
    """
    # ── Prepare per-run sample vectors (daily cross-room means) ───────────
    run_order = list(daily_df.index.get_level_values("run").unique())
    samples: dict[str, np.ndarray] = {}
    for run in run_order:
        run_data = daily_df.xs(run, level="run")
        daily_means = run_data.groupby(level="day")[kpi_col].mean().dropna()
        samples[run] = daily_means.values

    n_per_group = {run: len(v) for run, v in samples.items()}

    # ── Omnibus: Kruskal-Wallis H test (independent groups) ───────────────
    groups = [samples[run] for run in run_order]
    h_stat, p_omni = _scipy_stats.kruskal(*groups)
    omnibus = {
        "test": "Kruskal-Wallis H test (independent groups)",
        "statistic": round(float(h_stat), 4),
        "p_value": round(float(p_omni), 6),
        "significant": bool(p_omni < alpha),
    }

    # ── Post-hoc pairwise: Mann-Whitney U + Welch's t ─────────────────────
    pairs = list(itertools.combinations(run_order, 2))
    raw_t_pvals  = []
    raw_mw_pvals = []
    t_stats      = []
    mw_stats     = []
    cohens_d     = []
    rank_biserial = []

    for r1, r2 in pairs:
        x = samples[r1]
        y = samples[r2]

        t_s, t_p = _scipy_stats.ttest_ind(x, y, equal_var=False)
        raw_t_pvals.append(t_p)
        t_stats.append(t_s)

        mw_u, mw_p = _scipy_stats.mannwhitneyu(x, y, alternative="two-sided")
        raw_mw_pvals.append(mw_p)
        mw_stats.append(mw_u)

        pooled_sd = np.sqrt((np.std(x, ddof=1) ** 2 + np.std(y, ddof=1) ** 2) / 2)
        d = float((np.mean(x) - np.mean(y)) / pooled_sd) if pooled_sd > 0 else 0.0
        cohens_d.append(round(d, 3))

        n1, n2 = len(x), len(y)
        r_rb = 1.0 - (2.0 * float(mw_u)) / (n1 * n2)
        rank_biserial.append(round(r_rb, 3))

    t_reject,  t_corr  = _holm(raw_t_pvals, alpha)
    mw_reject, mw_corr = _holm(raw_mw_pvals, alpha)

    posthoc_records = []
    for i, (r1, r2) in enumerate(pairs):
        posthoc_records.append({
            "run_a":            r1,
            "run_b":            r2,
            "t_stat":           round(float(t_stats[i]), 4),
            "t_p_raw":          round(raw_t_pvals[i], 6),
            "t_p_corrected":    t_corr[i],
            "t_significant":    t_reject[i],
            "t_stars":          _stars(t_corr[i]),
            "mw_stat":          float(mw_stats[i]),
            "mw_p_raw":         round(raw_mw_pvals[i], 6),
            "mw_p_corrected":   mw_corr[i],
            "mw_significant":   mw_reject[i],
            "mw_stars":         _stars(mw_corr[i]),
            "cohens_d":         cohens_d[i],
            "d_interpretation": _d_size(cohens_d[i]),
            "rank_biserial_r":  rank_biserial[i],
        })
    posthoc_df = pd.DataFrame(posthoc_records)

    # Significance matrix (Mann-Whitney U stars).
    sig_matrix = pd.DataFrame("", index=run_order, columns=run_order)
    for rec in posthoc_records:
        sig_matrix.loc[rec["run_a"], rec["run_b"]] = rec["mw_stars"]
        sig_matrix.loc[rec["run_b"], rec["run_a"]] = rec["mw_stars"]
    np.fill_diagonal(sig_matrix.values, "—")

    return {
        "kpi":         kpi_col,
        "n_per_group": n_per_group,
        "omnibus":     omnibus,
        "posthoc":     posthoc_df,
        "sig_matrix":  sig_matrix,
        "runs":        run_order,
    }

