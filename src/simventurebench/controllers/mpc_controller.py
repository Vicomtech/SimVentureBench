"""Occupancy-aware MPC controller for CO2/ventilation control."""
from __future__ import annotations

import warnings

import numpy as np

from simventurebench.sim.occupancy import load_occupancy_profile, load_occupancy_profiles
from simventurebench.protocol.ventilation import (
    CO2_OPERATING_TARGET,
    CO2_OUTDOOR_PPM,
    CO2_PER_PERSON_LS,
    NATURAL_VENT_ACH,
    VENT_MIN,
    VENT_MAX,
    discretise_ach,
)

try:
    with warnings.catch_warnings():
        # do-mpc announces its optional ONNX and OPC UA extras on every import; the MPC uses neither.
        warnings.filterwarnings("ignore", message="The (ONNX|opcua) feature is not available")
        import do_mpc as _do_mpc
    _DO_MPC_AVAILABLE = True
except ImportError:  # pragma: no cover
    _DO_MPC_AVAILABLE = False

#: Tracks the common operating target, identically to every other arm.
MPC_CO2_SETPOINT: float = CO2_OPERATING_TARGET

#: Penalty on the soft comfort constraint.
#:
#: Bounded by argument, not tuned: the stage cost is ``u / VENT_MAX`` in [0, 1],
#: so making one ppm of violation outweigh a full step at maximum ventilation
#: requires ``rho > 1``. This is two orders above that floor. **Its exact value is
#: shown not to matter** -- see the MPC sweep over rho in {10, 100, 1000}. A weight
#: demonstrated to be irrelevant is worth more than one argued to be right.
MPC_COMFORT_PENALTY: float = 100.0

#: Prediction horizon [steps], derived rather than chosen.
#:
#: ``N = ceil(tau_1 / dt)`` with ``tau_1 = 1/lambda_0 = 37.5 min`` at the median
#: occupied total ACH (1.60/h) and ``dt`` = 10 min. The horizon must span the
#: plant's dominant time constant or the controller cannot anticipate a load it
#: has time to act on.
#:
#: 🔴 This was **1** until 2026-08-25, i.e. a single 10-minute step. With the
#: air-minimising objective that setting is not merely weak, it is degenerate:
#: one step never sees the constraint coming, so the controller emits 0.000 ACH
#: throughout. The old tracking objective hid that by reacting to present error.
MPC_N_HORIZON: int = 4

#: MPC timestep [minutes]. Kept equal to the simulation interval; callers pass it
#: explicitly. Was 5 while every reported run used 10 -- the same
#: tuned-at-one-interval, run-at-another defect an earlier PI arm had.
MPC_T_STEP: int = 10


class MPCController:
    """Occupancy-aware Model Predictive Controller for CO2/ventilation control.

    Uses ``do_mpc`` to solve a finite-horizon optimal control problem at every
    timestep.  The controller receives the current CO2 measurement and the
    actual minute of the day, then returns the optimal mechanical ventilation
    rate [ACH] for the next timestep.

    CO2 dynamics model (continuous-time, 1-state)::

        dCO2/dt = 1000 · occ · q_p · 60 / V
                + (vent_mech + vent_nat) · (CO2_out − CO2) / 60

    where ``vent_nat = 0.35 ACH`` is the constant natural ventilation that the
    simulator always applies (matching ``BuildingSimulator`` internals).

    **Objective: minimise air subject to a soft comfort constraint**::

        lterm = vent / VENT_MAX                       # air is the only cost
        soft constraint:  CO2 <= co2_setpoint         # comfort, penalty rho
        rterm(vent) = 0                               # see below

    This replaced a symmetric quadratic tracking cost ``(CO2 − setpoint)²`` with
    a Δu penalty and **no ventilation term at all**, under which the arm could not
    trade air against CO2 -- so "MPC uses more air" was true by construction. It
    was also driven to sit *at* 700 while every other arm merely stays *below* it:
    measured, mean ACH applied while CO2 was already under 650 ppm was **1.111**,
    against 0.242 for the SIMC PID and 0.155 for the clairvoyant ideal.

    The one-sided form matches the KPI, which only ever punishes CO2 *above* a
    threshold, and it is **literally the clairvoyant's definition** (:func:`
    simventurebench.controllers.clairvoyant.ideal_total_ach`: "smallest total ACH that holds CO2 at or
    below the target"). The two arms are therefore the *same optimisation
    problem*, differing only in horizon and in forecast quality -- which is what
    makes MPC-vs-ideal readable as **the cost of forecasting a median occupancy
    climatology instead of knowing the truth**.

    ``rterm = 0`` is a decision, not an omission: nothing in the KPI rewards
    actuator smoothness, so a Δu penalty would be tuning to taste. Same discipline
    as the PID dead band -- the headline arm optimises only what is scored,
    ``actuator_travel_ach`` and ``switch_count`` are reported as the honest
    consequence, and a smoothing variant belongs with the sensitivity sweeps.

    Args:
        room_id:       1-indexed room identifier (used only for labelling).
        volume:        Room volume [m³].  Obtain from ``sim.volume`` after reset.
        occ_profile:   Median occupancy per minute, shape ``(1440,)``.
                       Load with :func:`load_occupancy_profiles`.
        co2_setpoint:  Operating target [ppm]; the soft upper bound on CO2.
        comfort_penalty: Penalty on the soft ``CO2 <= co2_setpoint`` constraint.
                       Bounded below by 1 (see :data:`MPC_COMFORT_PENALTY`); its
                       exact value is shown not to matter.
        vent_limits:   ``(min, max)`` mechanical ventilation [ACH].
        n_horizon:     MPC prediction horizon [steps].
        t_step:        MPC timestep [minutes].  Must match simulation timestep.
        discretise:    If True (default), quantise output to 0.25 ACH steps.
        co2_outdoor:   Outdoor CO2 the prediction model assumes [ppm] (outdoor-CO2 runs).
    """

    def __init__(
        self,
        room_id: int,
        volume: float,
        occ_profile: np.ndarray,
        co2_setpoint: float = MPC_CO2_SETPOINT,
        comfort_penalty: float = MPC_COMFORT_PENALTY,
        vent_limits: tuple[float, float] = (VENT_MIN, VENT_MAX),
        n_horizon: int = MPC_N_HORIZON,
        t_step: int = MPC_T_STEP,
        discretise: bool = True,
        co2_outdoor: float = CO2_OUTDOOR_PPM,
    ) -> None:
        if not _DO_MPC_AVAILABLE:
            raise ImportError(
                "do_mpc is required for MPCController.  "
                "Install it with:  pip install do_mpc"
            )

        self.room_id = room_id
        self._occ_profile = occ_profile
        self._n_horizon = n_horizon
        self._t_step = t_step
        self._discretise = discretise
        self._co2_outdoor = co2_outdoor
        self._current_minute: int = 0
        self._current_people: float | None = None
        self._ready: bool = False

        # ── Build do_mpc model ─────────────────────────────────────────────
        model = _do_mpc.model.Model("continuous")
        co2_var = model.set_variable("_x", "co2")
        vent_var = model.set_variable("_u", "vent")
        occ_var = model.set_variable("_tvp", "occ")

        total_vent = vent_var + NATURAL_VENT_ACH
        model.set_rhs(
            "co2",
            1000.0 * occ_var * CO2_PER_PERSON_LS * 60.0 / volume
            + total_vent * (co2_outdoor - co2_var) / 60.0,
        )
        model.setup()

        # ── Configure MPC ──────────────────────────────────────────────────
        mpc = _do_mpc.controller.MPC(model)
        mpc.set_param(
            n_horizon=n_horizon,
            n_robust=0,
            open_loop=0,
            t_step=float(t_step),
            state_discretization="collocation",
            collocation_type="radau",
            collocation_deg=2,
            collocation_ni=5,
            store_full_solution=False,
            nlpsol_opts={
                "ipopt.print_level": 0,
                "ipopt.sb": "yes",
                "print_time": 0,
            },
        )

        # Air is the entire objective; comfort is a constraint, not a rival term.
        # mterm must be a function of states only, so it carries no cost here --
        # the horizon is short and every step's air is already priced in lterm.
        mpc.set_objective(mterm=0.0 * co2_var, lterm=vent_var / VENT_MAX)
        mpc.set_rterm(vent=0.0)
        mpc.set_nl_cons(
            "co2_upper", co2_var, ub=co2_setpoint,
            soft_constraint=True, penalty_term_cons=comfort_penalty,
        )

        lo, hi = vent_limits
        mpc.bounds["lower", "_u", "vent"] = lo
        mpc.bounds["upper", "_u", "vent"] = hi

        # ── Time-varying occupancy forecast ────────────────────────────────
        tvp_template = mpc.get_tvp_template()

        def tvp_fun(t_now):  # noqa: ARG001
            for k in range(n_horizon + 1):
                minute = (self._current_minute + k * t_step) % 1440
                tvp_template["_tvp", k, "occ"] = (
                    self._occ_profile[minute] if self._current_people is None
                    else self._current_people
                )
            return tvp_template

        mpc.set_tvp_fun(tvp_fun)
        mpc.setup()

        self._mpc = mpc

    # ── Public interface ───────────────────────────────────────────────────

    def reset(self, co2_initial: float | None = None) -> None:
        """Reinitialise MPC state.  Call once at the start of each new day."""
        x0 = np.array([[self._co2_outdoor if co2_initial is None else co2_initial]])
        self._mpc.reset_history()
        self._mpc.x0 = x0
        self._mpc.set_initial_guess()
        self._ready = True

    def __call__(self, co2: float, time_of_day: int, people: float | None = None) -> float:
        """Return optimal mechanical ventilation [ACH] for current conditions.

        Args:
            co2:         Measured room CO2 [ppm].
            time_of_day: Current minute of the day (0–1439).
            people:      True current occupancy. If given, it replaces the median
                         forecast and is held across the whole horizon -- the
                         "true occupancy" variant, the clairvoyant's information set.

        Returns:
            Mechanical ventilation rate [ACH] to pass to ``sim.step()``.
        """
        if not self._ready:
            self.reset(co2)
        self._current_minute = time_of_day
        self._current_people = people
        raw = self._mpc.make_step(np.array([[co2]])).item()  # a 1x1 array; numpy 2.5 refuses float() on it
        return discretise_ach(raw) if self._discretise else raw
