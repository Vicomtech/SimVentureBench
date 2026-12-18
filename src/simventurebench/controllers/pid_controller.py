"""Discrete PID controller for CO2-to-ventilation control."""
from __future__ import annotations

from typing import Any

from simventurebench.protocol.ventilation import (
    CO2_OPERATING_TARGET,
    CO2_OUTDOOR_PPM,
    CO2_SCORING_LIMIT,
    CONTROL_INTERVAL_MIN,
    VENT_MIN,
    VENT_MAX,
    discretise_ach,
)

#: The controller tracks the common operating target, NOT the scoring threshold.
#: Tracking the threshold itself would accrue exceedance by construction.
CO2_SETPOINT: float = CO2_OPERATING_TARGET

#: **The search box any method tuning this controller must stay inside.**
#: These are the pre-registered endpoints of the PID gain grid
#: (``simventurebench.runners.pid_grid.KP_MAGNITUDE`` and ``TAU_I_MIN``), lifted here so
#: the classical sweep and the LLM tuner cannot drift apart -- ``pid_grid`` asserts its
#: grid still matches.
#:
#: Sharing the box is the point, not a convenience. The "87x" of an early LLM-Tuner run
#: measured *reachability, not effort*: the baseline's shared-scale sweep reached
#: exactly one ``tau_i`` while the LLM tuner reached [10.4, 26025] min, so the two
#: were never searching the same space. Put both in this box and the only
#: remaining difference is resolution and strategy -- which is what LLM-Tuner should be
#: measuring. The derived gains sit inside it, so the LLM can always match the
#: baseline; and the Nyquist line ``2*h`` = 20 min lies *within* it on purpose, so
#: a tuner is still free to wander into the region where the discrete integrator
#: is unresolvable. That it might do so is a finding, not something to fence off.
KP_MAGNITUDE_BOUNDS: tuple[float, float] = (0.0032, 0.032)
TAU_I_BOUNDS_MIN: tuple[float, float] = (8.0, 520.0)

#: SIMC integral-time cap as a multiple of the control interval: ``4*(tau_c+theta)``
#: with ``tau_c = theta = h/2``, so the cap is exactly ``4h``.
SIMC_TAU_I_INTERVALS: float = 4.0


def simc_pi_gains(
    setpoint: float = CO2_SETPOINT,
    timestep_min: float = CONTROL_INTERVAL_MIN,
    co2_outdoor: float = CO2_OUTDOOR_PPM,
) -> tuple[float, float, float]:
    """SIMC PI gains for the well-mixed box, derived rather than searched.

    The previous gains were a 0.175 scale factor
    picked off a Pareto front, which drifted out of date the moment the setpoint
    moved, because it was a *literal*. These are expressions in the protocol
    constants, so they cannot drift again: change the setpoint or the control
    interval and the gains follow.

    **Derivation.** Linearise the plant about ``(C'_0, lambda_0)`` with
    ``C' = C - C_outdoor`` and ``lambda`` the total ACH::

        dC'/dt = -lambda*C' + g   =>   G(s) = k/(tau_1*s + 1),
        k = -C'_0/lambda_0,   tau_1 = 1/lambda_0

    There is no transport delay, so Skogestad's half rule leaves only the
    sampling term: ``theta = h/2``.  "Tight control" sets ``tau_c = theta``,
    hence ``tau_c + theta = h`` exactly, and the SIMC PI rules
    ``Kc = (1/k)*tau_1/(tau_c+theta)``, ``tau_I = min{tau_1, 4(tau_c+theta)}``
    collapse to::

        k_p   = -1 / (C'_0 * h)          <- lambda_0 cancels
        tau_I = min{tau_1, 4h}  ->  4h
        k_d   = 0                        <- a first-order model gives PI

    **``lambda_0`` cancelling is the load-bearing part**: the proportional gain
    does not depend on the operating ventilation rate, which is what makes a
    single *global* gain defensible across 14 rooms of different size.

    ``tau_I`` takes the ``4h`` cap rather than ``tau_1`` because our plant is
    bilinear -- ``tau_1 = 1/lambda_0`` runs 14 min (max ventilation) to 171 min
    (natural only), median 37.5 min occupied -- so the cap is both the
    operating-point-independent choice and the binding one in exactly the
    low-ventilation states where the integrator must build authority.

    Corroboration, from three unrelated directions: this ``|k_p|`` is 0.02105
    against the corrected Pistochini transplant of 0.02192 (**4 % apart**); SIMC
    prescribes PI and the 70-config PID gain grid independently found ``k_d`` irrelevant
    (mean |d%>800| = 0.037 over 35 pairs); and the ``4h`` cap gives 4 min at
    Pistochini's 1-minute loop against 40 min at our 10-minute one, which is why
    his ``tau_i = 8`` does not transplant although his ``k_p`` does.

    References: Skogestad, *J.
    Process Control* 13(4):291-309 (2003); Skogestad & Grimholt, *PID Control in
    the Third Millennium* ch. 5, pp. 147-175 (2012) -- the record the formulas
    were read from, half rule at eq. (5.12).

    Args:
        setpoint:     Operating target [ppm]. Must be above ``CO2_OUTDOOR_PPM``,
                      or there is no concentration difference to control against.
        timestep_min: Control interval ``h`` [minutes].
        co2_outdoor:  Outdoor CO2 the controller *assumes* [ppm] (varied in the outdoor-CO2 runs).

    Returns:
        ``(kp, ki, kd)``. Gains are negative because ``error = setpoint - CO2``.

    Raises:
        ValueError: If the setpoint is at or below outdoor CO2, or the timestep
            is not positive. Both make the derivation undefined rather than
            merely inaccurate, so they fail loudly instead of returning a gain
            with the wrong sign.
    """
    delta_c = setpoint - co2_outdoor
    if delta_c <= 0:
        raise ValueError(
            f"setpoint {setpoint} ppm is not above outdoor {co2_outdoor} ppm; "
            "the SIMC gain is undefined there"
        )
    if timestep_min <= 0:
        raise ValueError(f"timestep_min must be positive, got {timestep_min}")

    kp = -1.0 / (delta_c * (timestep_min / 60.0))
    tau_i_min = SIMC_TAU_I_INTERVALS * timestep_min
    return kp, kp / tau_i_min, 0.0


class PIDController:
    """Discrete PID controller with integral anti-windup.

    Designed for CO2-to-ventilation control.  Negative gains are conventional
    here because ``error = setpoint − CO2``: when CO2 exceeds the setpoint the
    error is negative, and a negative Kp flips the sign so ventilation
    increases.

    **Default gains are derived, not tuned** -- :func:`simc_pi_gains` computes
    them from ``setpoint`` and ``timestep_min``, so they follow both instead of
    going stale the way the previous 0.175 Ziegler-Nichols scale did when the
    setpoint moved. At the default 1000 ppm target (585 ppm above outdoor)
    and 10-minute interval that is ``k_p = -0.010256``, ``k_i = -0.00025641``
    (tau_i = 40 min), ``k_d = 0``; full proportional saturation (4.0 ACH) occurs
    390 ppm above setpoint, so the integrator carries most of the load. (At the
    former 700 ppm target: ``k_p = -0.021053``, saturation 190 ppm above setpoint.)

    Args:
        kp:             Proportional gain. None (default) derives it.
        ki:             Integral gain.     None (default) derives it.
        kd:             Derivative gain.   None (default) derives it -- to 0.0,
                        because SIMC's first-order model prescribes PI, not PID.
        setpoint:       Target CO2 [ppm]; default is :data:`CO2_SETPOINT`, the operating target.
        timestep_min:   Control interval [minutes] the gains are derived for.
                        **Only used for that derivation** -- the actual step size
                        is the per-call ``dt`` -- but the two must agree or the
                        controller is tuned for a loop it is not running in.
        co2_outdoor:    Outdoor CO2 the gain derivation assumes [ppm] (outdoor-CO2 runs).
        output_limits:  (min, max) mechanical ventilation [ACH].
        discretise:     If True (default), quantise output to 0.25 ACH steps.
        dead_band:      Symmetric error dead zone [ppm]; 0.0 (default) disables it.
                        Errors within ``±dead_band`` are treated as zero and larger
                        ones are shrunk toward zero by ``dead_band``, so the
                        actuator does not chase noise around the setpoint.
                        Pistochini et al. (2023) Eqs 7-8 use 100 ppm, verbatim
                        rationale: "This prevented excessive damper movement."

                        🔴 **The default stays 0.0 and that is a decision, not an
                        omission**. His 100 ppm was unusable at the old 700 /
                        800 ppm pair, where it was the *entire* margin and the
                        controller first acted after the scored exceedance began.
                        🔴 With the 1000 / 1215 ppm pair the margin is 215 ppm,
                        so 100 ppm is now admissible (first action at 1100 ppm) --
                        the "not sweepable" argument no longer holds; the dead-band
                        sweep should include it when rerun. Ours is also the milder case,
                        because output is quantised to 0.25 ACH (~12 ppm at the
                        derived gain), which suppresses *some* of the micro-movement
                        his continuous damper needed protecting from -- but **not
                        all of it**: the dead-band sweep measured a 25 ppm band still cutting
                        actuator travel **22.0 %** and switches **15.2 %** at
                        identical ``pct_time_above_limit``, for +3.0 % air. So 0 is
                        the default for simplicity and air cost, **not** because a
                        band has nothing left to do here. 50 ppm is past the knee
                        (4.3x the exceedance integral).

    Raises:
        ValueError: Propagated from :func:`simc_pi_gains` when a gain must be
            derived and the setpoint or timestep makes that undefined.
    """

    def __init__(
        self,
        kp: float | None = None,
        ki: float | None = None,
        kd: float | None = None,
        setpoint: float = CO2_SETPOINT,
        output_limits: tuple[float, float] = (VENT_MIN, VENT_MAX),
        discretise: bool = True,
        dead_band: float = 0.0,
        timestep_min: float = CONTROL_INTERVAL_MIN,
        co2_outdoor: float = CO2_OUTDOOR_PPM,
    ) -> None:
        # Derived together from one call so a partially-specified controller
        # cannot mix a caller's k_p with a derived k_i for a different setpoint.
        default_kp, default_ki, default_kd = simc_pi_gains(setpoint, timestep_min, co2_outdoor)
        self.kp = default_kp if kp is None else kp
        self.ki = default_ki if ki is None else ki
        self.kd = default_kd if kd is None else kd
        self.setpoint = setpoint
        self.timestep_min = timestep_min
        self.output_limits = output_limits
        self.discretise = discretise
        self.dead_band = dead_band
        self._integral: float = 0.0
        self._prev_error: float | None = None

    def reset(self) -> None:
        """Clear accumulated integral and previous error (call between days)."""
        self._integral = 0.0
        self._prev_error = None

    def __call__(self, co2: float, dt: float = 1.0) -> float:
        """Return mechanical ventilation [ACH] for the current CO2 [ppm].

        Args:
            co2: Current room CO2 concentration [ppm].
            dt:  Time elapsed since last call [minutes].
        """
        lo, hi = self.output_limits
        error = self.setpoint - co2
        if self.dead_band:
            # Pistochini Eqs 7-8, as a symmetric dead zone: inside the band the
            # error is zero, outside it is shrunk toward zero by the band width.
            error = (1.0 if error > 0 else -1.0) * max(0.0, abs(error) - self.dead_band)

        p = self.kp * error

        if self._prev_error is None:
            d = 0.0
        else:
            d = self.kd * (error - self._prev_error) / dt
        self._prev_error = error

        self._integral += self.ki * error * dt
        output = p + self._integral + d

        # Anti-windup: back-clamp the integral when output saturates.
        if output > hi:
            self._integral = hi - p - d
            output = hi
        elif output < lo:
            self._integral = lo - p - d
            output = lo

        if self.discretise:
            output = discretise_ach(output)

        return output


def derived_pid(setpoint: float, kp_magnitude: float | None = None, tau_i: float | None = None,
                dead_band: float = 0.0, co2_outdoor: float = CO2_OUTDOOR_PPM) -> PIDController:
    """PID-Derived, with optional overrides of its derived SIMC gains.

    With neither override this is exactly ``PIDController(setpoint=...)``, the derived
    SIMC gains. Setting one holds the other at its derived value, so a sweep moves one
    axis at a time.

    Args:
        setpoint: Operating target [ppm].
        kp_magnitude: |k_p| [ACH/ppm]; the sign is applied here, since
            ``error = setpoint - CO2`` makes the gain negative. None derives it.
        tau_i: Integral time [min]. None derives it (4x the control interval, 40 min).
        dead_band: Symmetric error dead zone [ppm]; 0 is the paper's arm.
        co2_outdoor: Outdoor CO2 the gain derivation assumes [ppm].
    """
    if kp_magnitude is None and tau_i is None:
        return PIDController(setpoint=setpoint, dead_band=dead_band, co2_outdoor=co2_outdoor)
    kp_derived, _, _ = simc_pi_gains(setpoint=setpoint, co2_outdoor=co2_outdoor)
    kp = kp_derived if kp_magnitude is None else -abs(kp_magnitude)
    tau_i = SIMC_TAU_I_INTERVALS * CONTROL_INTERVAL_MIN if tau_i is None else tau_i
    return PIDController(kp=kp, ki=kp / tau_i, kd=0.0, setpoint=setpoint, dead_band=dead_band)


class LimitOverride:
    """Wrap a controller with LLM-Meta's override: ``VENT_MAX`` at or above the scored limit.

    The same condition as :func:`simventurebench.llm.strategy_controller.evaluate_strategy`'s
    safety floor (``co2 >= limit``), applied to the reading the controller sees.
    The inner controller still runs every step, so its state evolves as it would.
    """

    def __init__(self, inner: PIDController, co2_limit: float = CO2_SCORING_LIMIT) -> None:
        self.inner = inner
        self.co2_limit = co2_limit

    def __call__(self, co2: float, **kwargs: Any) -> float:
        rate = self.inner(co2, **kwargs)
        return VENT_MAX if co2 >= self.co2_limit else rate

    def reset(self, *args: Any) -> None:
        self.inner.reset(*args)


#: Derivative handling of the PID gain grid (:mod:`simventurebench.runners.pid_grid`). The
#: former incumbent's k_d/k_p ratio is a time constant of 0.362 min; Pistochini has no
#: derivative term at all, so both are searched. Kept here so PID-PerRoom's baseline can map
#: its picks to gains without the grid runner.
TAU_D_MIN: dict[str, float] = {"kd_ratio": 0.3619, "kd_zero": 0.0}


def grid_gains(tau_i: float, kp_magnitude: float, kd_mode: str) -> tuple[float, float, float]:
    """Return (k_p, k_i, k_d) for one point of the PID gain grid.

    Gains are negative: more CO2 means more ventilation. ``k_i = k_p / tau_i``
    is the definition of the integral time constant, which is exactly what the
    old shared-scale search could not vary.

    Args:
        tau_i:        Integral time constant [min].
        kp_magnitude: |k_p| [ACH/ppm].
        kd_mode:      Key of :data:`TAU_D_MIN`.

    Returns:
        (k_p, k_i, k_d).
    """
    kp = -kp_magnitude
    return kp, kp / tau_i, kp * TAU_D_MIN[kd_mode]
