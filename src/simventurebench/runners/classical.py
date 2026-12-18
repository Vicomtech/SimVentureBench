"""Shared-simulation runner for every classical (non-LLM) ventilation arm.

One runner, one arm registry (:data:`ARMS`): every classical arm shares one day loop,
so the seeding (:mod:`simventurebench.protocol.seeds`) and sensor-noise
(:mod:`simventurebench.protocol.sensor_noise`) hooks are wired once.

Every arm here tracks :data:`simventurebench.protocol.ventilation.CO2_OPERATING_TARGET`; KPIs are scored
against :data:`simventurebench.protocol.ventilation.CO2_SCORING_LIMIT` in :mod:`simventurebench.analysis.kpi`.

Run from the repo root::

    python -m simventurebench.runners.classical --arm linear_dcv
    python -m simventurebench.runners.classical --arm p_only --days 2 --output-dir /tmp/smoke
    python -m simventurebench.runners.classical --arm pid_derived --sensor-sigma 75
    python -m simventurebench.runners.classical --list
"""
from __future__ import annotations

from simventurebench import paths
import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from tqdm import tqdm


from simventurebench.controllers.clairvoyant import ClairvoyantController
from simventurebench.controllers.classical_controllers import (
    DCVThresholdController,
    FixedRateController,
    POnlyController,
    VentilationResetController,
)
from simventurebench.analysis.tracker import log_experiment
from simventurebench.analysis.logger import ExperimentLogger
from simventurebench.protocol.config import CONFIG, N_DAYS, ROOMS, TIMESTEP
from simventurebench.controllers.mpc_controller import (
    MPC_CO2_SETPOINT,
    MPC_N_HORIZON,
    MPC_COMFORT_PENALTY,
    MPCController,
)
from simventurebench.sim.occupancy import load_occupancy_profiles
from simventurebench.controllers.pid_controller import LimitOverride, PIDController, derived_pid
from simventurebench.protocol.seeds import SEED_LIST_ID, SEED_LIST_SUFFIX, isolate_global_rng, seed_day
from simventurebench.protocol.sensor_noise import NoisySensor
from simventurebench.sim.simulator import BuildingSimulator, plant_config
from simventurebench.protocol.stress_profiles import PROFILES, STRESS_RESULTS_ROOT, force_profile
from simventurebench.protocol.ventilation import (
    CO2_OPERATING_TARGET,
    CO2_OUTDOOR_PPM,
    CO2_PER_PERSON_LS,
    CO2_SCORING_LIMIT,
    VENT_MAX,
    VENT_MIN,
)


@dataclass(frozen=True)
class ArmSpec:
    """One classical arm: how to build it, how to call it, and how to label it.

    ``build`` receives ``(room_id, sim, co2_target)``. The target is passed rather
    than read from :mod:`simventurebench.protocol.ventilation` so the margin below the scoring limit can
    be swept -- it is a per-arm *configuration choice*, not a
    protocol constant. The protocol constants are the scoring limit and the
    occupancy days.
    """

    build: Callable[[int, BuildingSimulator, float], Any]
    tag: str
    subdir: str
    needs_time: bool = False
    needs_people: bool = False
    reset_needs_co2: bool = False


def _build_mpc(room_id: int, sim: BuildingSimulator, co2_target: float) -> MPCController:
    return MPCController(
        room_id=room_id,
        volume=sim.volume[room_id],
        occ_profile=_occ_profiles()[room_id],
        co2_setpoint=co2_target,
        comfort_penalty=MPC_RHO,
        vent_limits=(VENT_MIN, VENT_MAX),
        n_horizon=MPC_HORIZON,
        t_step=TIMESTEP,
        co2_outdoor=CONTROLLER_OUTDOOR_PPM,
    )


#: PID dead band [ppm] for the dead-band sweep. **0.0 is the headline arm and
#: that is a decision, not an omission** -- see ``PIDController``'s ``dead_band``. Sweepable via
#: ``--pid-dead-band`` so the "standard practice includes a dead band" objection is
#: answered with data. Bands at or beyond the operating margin are rejected: the
#: controller would first act after the exceedance it is scored on has begun. That
#: excluded Pistochini's 100 ppm at the old 700/800 pair; at the 1000/1215 pair
#: (215 ppm margin) it is admissible.
PID_DEAD_BAND: float = 0.0

#: Overrides for ``pid_derived``'s derived SIMC gains, in the same units as the
#: shared search box: ``PID_KP`` is a **magnitude** (sign is applied here, since
#: ``error = setpoint - CO2`` makes the gain negative) and ``PID_TAU_I`` is the
#: integral time in minutes. None (default) means "derive it", which keeps the
#: headline arm on :func:`simc_pi_gains` and cannot go stale.
#:
#: These exist for the **sensor-noise mechanism check**. The noise runs found that the
#: SIMC gains degrade 746x under sigma = 75 sensor noise where the earlier incumbent did not, and
#: attributed it to integrator speed (tau_i 520 -> 40 min). Holding ``k_p`` at the
#: derived value and moving only ``tau_i`` isolates that claim from the other two
#: gains the incumbent also differed in.
PID_KP: float | None = None
PID_TAU_I: float | None = None
#: PID (global) with LLM-Meta's hard rule: the maximum rate whenever the reading is at
#: or above the scored limit. The control for what that rule alone buys; see
#: :class:`LimitOverride`.
PID_LIMIT_OVERRIDE: bool = False

#: Multiplier on the fixed-rate arm's ASHRAE design flow (the fixed-rate sweep).
FIXED_RATE_SCALE: float = 1.0

#: Absolute constant ACH for the fixed-rate arm, overriding the design lookup.
#: The matched-mean twin: pin a constant-ACH arm to another arm's measured mean
#: so "did the strategy help, or did it just move more air?" has an answer.
FIXED_RATE_ACH: float | None = None

#: Number of discrete steps in the DCV threshold ladder (the DCV-steps sweep). Its
#: *threshold* axis is already the ``--co2-target`` sweep -- this is the other,
#: genuinely distinct DCV knob.
DCV_N_STEPS: int = 10

#: Plant-side scenario overrides (the generation-rate and outdoor-CO2 runs). They reach archABM only; the
#: controllers keep their own assumptions unless told otherwise below, which is
#: what makes a leg a *mis-specification* test.
#: ``PLANT_OUTDOOR_PPM`` moves archABM's ``CO2_background``, and with it the CO2
#: every simulated day starts from (the simulator reads it from the config).
PLANT_OUTDOOR_PPM: float = CO2_OUTDOOR_PPM
#: Occupant CO2 generation delivered by the plant [L/h at 20 C, 0.95 atm], i.e. in
#: the units of ``CO2_PER_PERSON_LS * 3600`` (nominal 20.33). None keeps the config.
PLANT_GENERATION_LH: float | None = None

#: Outdoor CO2 the controllers *assume* [ppm] (the outdoor-CO2 runs' informed case). Read by
#: every arm whose law or model contains outdoor CO2; ``fixed_rate`` does not, which
#: makes it the leak check for this flag.
CONTROLLER_OUTDOOR_PPM: float = CO2_OUTDOOR_PPM

#: MPC variants: comfort penalty rho, horizon N, and true current occupancy
#: in place of the median forecast.
MPC_RHO: float = MPC_COMFORT_PENALTY
MPC_HORIZON: int = MPC_N_HORIZON
MPC_TRUE_OCCUPANCY: bool = False

#: Stress profile: one of :data:`simventurebench.protocol.stress_profiles.PROFILES` forced into every room in place of
#: the seeded agents, for a single day. None runs the stochastic protocol.
STRESS_PROFILE: str | None = None

#: Trained policy for the ``rl_ppo`` arm (a ``model.zip`` written by src/simventurebench/runners/train_rl.py)
#: and the label naming its training replicate in the results path.
RL_MODEL_PATH: str | None = None
RL_REPLICATE: str | None = None

_OCC_CACHE: dict[int, Any] | None = None
_RL_MODEL_CACHE: dict[str, Any] = {}


def _occ_profiles() -> dict[int, Any]:
    """Load (once) the median occupancy profiles the MPC forecasts against."""
    global _OCC_CACHE
    if _OCC_CACHE is None:
        _OCC_CACHE = load_occupancy_profiles()
    return _OCC_CACHE


def _build_rl(room_id: int, sim: BuildingSimulator, co2_target: float) -> Any:
    """The RL arm: one trained policy shared by every room.

    stable-baselines3 is imported here rather than at module level so the other
    arms do not load torch.
    """
    if RL_MODEL_PATH is None:
        raise ValueError("--arm rl_ppo needs --rl-model <path to model.zip>")
    from stable_baselines3 import PPO

    from simventurebench.controllers.rl_controller import RLController, ppo_policy

    if RL_MODEL_PATH not in _RL_MODEL_CACHE:
        # PPO.load re-seeds Python's global RNG with the training seed. Controllers
        # are built after the first day is seeded, so unguarded it replaces day 0's
        # occupancy with a different day and silently unpairs it.
        with isolate_global_rng():
            _RL_MODEL_CACHE[RL_MODEL_PATH] = PPO.load(RL_MODEL_PATH, device="cpu")
    return RLController(ppo_policy(_RL_MODEL_CACHE[RL_MODEL_PATH]), co2_target,
                        co2_outdoor=CONTROLLER_OUTDOOR_PPM)


def _pid_global(setpoint: float) -> PIDController:
    """The headline PID arm, with the module's gain overrides applied (:func:`derived_pid`)."""
    return derived_pid(setpoint, PID_KP, PID_TAU_I, PID_DEAD_BAND, CONTROLLER_OUTDOOR_PPM)


def _pid_global_arm(setpoint: float) -> PIDController | LimitOverride:
    """PID (global), with LLM-Meta's override when ``PID_LIMIT_OVERRIDE`` is set."""
    pid = _pid_global(setpoint)
    return LimitOverride(pid) if PID_LIMIT_OVERRIDE else pid


ARMS: dict[str, ArmSpec] = {
    # fixed_rate has no operating target: it is a constant 62.1 design flow, which
    # is the whole definition of the arm. It is therefore margin-invariant, and a
    # useful anchor in the sweep for exactly that reason.
    "fixed_rate":     ArmSpec(lambda r, s, t: FixedRateController(r, FIXED_RATE_SCALE, FIXED_RATE_ACH),
                              "fixed_rate", "fixed_rate"),
    "p_only":         ArmSpec(lambda r, s, t: POnlyController(r, co2_off=CONTROLLER_OUTDOOR_PPM, co2_full=t),
                              "p_only", "p_only"),
    "linear_dcv":            ArmSpec(lambda r, s, t: DCVThresholdController(r, co2_setpoint=t, co2_min=CONTROLLER_OUTDOOR_PPM,
                                                                     n_steps=DCV_N_STEPS),
                              "linear_dcv", "linear_dcv"),
    "vent_reset":     ArmSpec(lambda r, s, t: VentilationResetController(r, co2_target=t,
                                                                         co2_outdoor=CONTROLLER_OUTDOOR_PPM),
                              "vent_reset", "vent_reset"),
    "pid_derived":     ArmSpec(lambda r, s, t: _pid_global_arm(t),
                              "pid_derived", "pid_derived"),
    "mpc_forecast":            ArmSpec(_build_mpc, "mpc_forecast", "mpc_forecast", needs_time=True, reset_needs_co2=True),
    # The clairvoyant ideal is a normaliser, not a proposed controller. It reads
    # true CO2 and true occupancy, bypassing NoisySensor: it is the noise-free
    # reference of the sensor-noise runs.
    "occupancy_aware":    ArmSpec(lambda r, s, t: ClairvoyantController(s.volume[r], t, TIMESTEP,
                                                                    co2_outdoor=CONTROLLER_OUTDOOR_PPM),
                              "occupancy_aware", "occupancy_aware", needs_people=True),
    # Trained by src/simventurebench/runners/train_rl.py on occupancy days disjoint from the seed list, so
    # all 100 protocol days are held out. Observes CO2 and time, never occupancy.
    "rl_ppo":             ArmSpec(_build_rl, "rl_ppo", "rl_ppo", needs_time=True),
}


def run_suffix(co2_target: float, sensor_sigma: float) -> str:
    """Directory and tracker-label suffix naming every non-default sweep axis.

    Every sweep axis reaches the path, and the tracker label is built from the
    same string -- a row and its directory can never disagree. Add new axes here
    and nowhere else. Until 2026-08-25 only co2_target did, so every sensor-noise run
    would have written into -- and silently destroyed -- the clean sigma=0
    results while the tracker row claimed they were distinct.
    """
    parts = [
        (co2_target != CO2_OPERATING_TARGET,           f"_target{co2_target:.0f}"),
        (sensor_sigma != 0,                            f"_noise{sensor_sigma:g}"),
        (PID_DEAD_BAND != 0,                           f"_db{PID_DEAD_BAND:g}"),
        (FIXED_RATE_SCALE != 1.0,                      f"_fr{FIXED_RATE_SCALE:g}"),
        (FIXED_RATE_ACH is not None,                   f"_ach{FIXED_RATE_ACH or 0:g}"),
        (DCV_N_STEPS != 10,                            f"_steps{DCV_N_STEPS:g}"),
        (PID_KP is not None,                           f"_kp{PID_KP or 0:g}"),
        (PID_TAU_I is not None,                        f"_taui{PID_TAU_I or 0:g}"),
        (PID_LIMIT_OVERRIDE,                           "_limit_override"),
        (PLANT_GENERATION_LH is not None,              f"_gen{PLANT_GENERATION_LH or 0:g}"),
        (PLANT_OUTDOOR_PPM != CO2_OUTDOOR_PPM,         f"_out{PLANT_OUTDOOR_PPM:g}"),
        (CONTROLLER_OUTDOOR_PPM != CO2_OUTDOOR_PPM,    f"_ctlout{CONTROLLER_OUTDOOR_PPM:g}"),
        (MPC_RHO != MPC_COMFORT_PENALTY,               f"_rho{MPC_RHO:g}"),
        (MPC_HORIZON != MPC_N_HORIZON,                 f"_N{MPC_HORIZON}"),
        (MPC_TRUE_OCCUPANCY,                           "_realised_occupancy"),
        (STRESS_PROFILE is not None,                   f"_stress-{STRESS_PROFILE}"),
        (RL_REPLICATE is not None,                     f"_{RL_REPLICATE}"),
        (SEED_LIST_SUFFIX != "",                       SEED_LIST_SUFFIX),
    ]
    return "".join(tag for active, tag in parts if active)


def _rates(spec: ArmSpec, controllers: dict[int, Any], sim: BuildingSimulator,
           obs: dict[int, float]) -> dict[int, float]:
    """Each room's mechanical rate [ACH] for the next interval, from what the arm may see."""
    if spec.needs_time and MPC_TRUE_OCCUPANCY:
        return {r: controllers[r](obs[r], sim.time_of_day, sim.people[r]) for r in ROOMS}
    if spec.needs_time:
        return {r: controllers[r](obs[r], sim.time_of_day) for r in ROOMS}
    if spec.needs_people:
        # True CO2, not obs: the ideal is the reference, not a sensor arm.
        return {r: controllers[r](sim.co2[r], sim.people[r]) for r in ROOMS}
    return {r: controllers[r](obs[r], dt=TIMESTEP) for r in ROOMS}


def saved_days(co2_csv: Path) -> int:
    """Number of days in a saved run, from its CO2 file (rows are room, day)."""
    with open(co2_csv) as handle:
        next(handle)
        return len({line.split(",", 2)[1] for line in handle})


def run_experiment(
    arm: str,
    n_days: int = N_DAYS,
    output_dir: str | None = None,
    sensor_sigma: float = 0.0,
    co2_target: float = CO2_OPERATING_TARGET,
    tracker_path: str | None = str(paths.TRACKER),
) -> str:
    """Run one classical arm over the shared seeded protocol.

    Args:
        arm: Key of :data:`ARMS`.
        n_days: Number of simulated days.
        output_dir: Destination directory; defaults to ``results/<arm subdir>``.
        sensor_sigma: CO2 sensor noise [ppm] applied to the controller's
            observation only. 0.0 leaves the run noiseless.
        co2_target: Operating target the arm tracks [ppm]. Defaults to the shared
            CO2_OPERATING_TARGET. Vary it to sweep the margin below the scoring
            limit -- notably ``co2_target=CO2_SCORING_LIMIT`` reproduces the
            pre-decoupling configuration, which is the like-for-like point against
            the RL arm (trained against an 800 ppm objective).
        tracker_path: Where to append the tracker row. Pass None for smoke tests
            and short probes -- otherwise a 2-day throwaway lands in the shared
            history beside the 100-day production runs and has to be cleaned out
            by hand afterwards.

    Returns:
        The directory results were written to.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; choose from {sorted(ARMS)}")
    spec = ARMS[arm]
    # A non-default configuration of the same arm must not silently overwrite the
    # default run or collide with it in the tracker.
    suffix = run_suffix(co2_target, sensor_sigma)
    results_root = STRESS_RESULTS_ROOT if STRESS_PROFILE else str(paths.RESULTS)
    out_dir = output_dir or f"{results_root}/{spec.subdir}{suffix}"
    prefix = f"{spec.tag}_"
    saved = Path(out_dir) / f"{prefix}co2.csv"
    if output_dir is None and saved.exists() and saved_days(saved) != n_days:
        # A same-length re-run repeats the saved run exactly; a shorter one would replace it.
        raise SystemExit(f"{out_dir} holds a {saved_days(saved)}-day run; "
                         f"give --output-dir for a {n_days}-day run")

    t0 = time.perf_counter()
    sim = BuildingSimulator(config=plant_config(PLANT_OUTDOOR_PPM, PLANT_GENERATION_LH),
                            rooms=ROOMS, timestep=TIMESTEP)
    logger = ExperimentLogger(rooms=ROOMS, n_days=n_days, timestep=TIMESTEP)
    sensor = NoisySensor(sigma_ppm=sensor_sigma)

    seed_day(0)
    sim.reset()
    if STRESS_PROFILE:
        force_profile(sim, STRESS_PROFILE)

    # Every controller build, reset and call is shielded: a controller that draws from the
    # global `random` (exploration noise, a client's retry jitter) would otherwise move the
    # occupancy archABM draws from it, and silently unpair the run (protocol.seeds).
    with isolate_global_rng():
        controllers = {r: spec.build(r, sim, co2_target) for r in ROOMS}

    for day in tqdm(range(n_days), desc=f"Shared sim {arm}", unit="day"):
        with isolate_global_rng():
            for r, c in controllers.items():
                c.reset(sim.co2[r]) if spec.reset_needs_co2 else c.reset()

        while not sim.day_complete:
            if sim.in_working_hours:
                obs = sensor.read(sim.co2)
                with isolate_global_rng():
                    vent = _rates(spec, controllers, sim, obs)
            else:
                vent = {r: 0.0 for r in ROOMS}
            sim.step(vent)
            logger.record(sim.day, sim.time_of_day, sim.co2, vent, sim.people)

        if day + 1 < n_days:
            seed_day(day + 1)
            sim.next_day()

    elapsed_s = time.perf_counter() - t0
    logger.save(out_dir, prefix=prefix)
    print(f"Saved to {out_dir}/")
    logger.print_summary()

    if tracker_path is None:
        print("  (tracker row skipped: tracker_path=None)")
        return out_dir

    log_experiment(
        controller=f"{spec.tag}{suffix}",
        rooms=ROOMS,
        n_days=n_days,
        timestep=TIMESTEP,
        config=CONFIG,
        seed_list=SEED_LIST_ID,
        logger=logger,
        elapsed_s=elapsed_s,
        output_dir=out_dir,
        tracker_path=tracker_path,
    )
    return out_dir


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--arm", choices=sorted(ARMS), help="which classical arm to run")
    parser.add_argument("--days", type=int, default=N_DAYS, help=f"simulated days (default {N_DAYS})")
    parser.add_argument("--output-dir", default=None, help="override the results directory")
    parser.add_argument("--sensor-sigma", type=float, default=0.0,
                        help="CO2 sensor noise [ppm] on the controller's observation")
    parser.add_argument("--co2-target", type=float, default=CO2_OPERATING_TARGET,
                        help=f"operating target [ppm] the arm tracks "
                             f"(default {CO2_OPERATING_TARGET:.0f}; pass "
                             f"{CO2_SCORING_LIMIT:.0f} for the pre-decoupling, RL-matched config)")
    parser.add_argument("--pid-dead-band", type=float, default=0.0,
                        help="PID dead band [ppm] (default 0 = the headline arm); "
                             "swept for sensitivity. Values >= the operating margin "
                             f"({CO2_SCORING_LIMIT - CO2_OPERATING_TARGET:.0f} ppm) are rejected.")
    parser.add_argument("--fixed-rate-scale", type=float, default=1.0,
                        help="multiplier on the fixed-rate arm's ASHRAE design flow")
    parser.add_argument("--fixed-rate-ach", type=float, default=None,
                        help="absolute constant ACH for the fixed-rate arm, overriding the design "
                             "lookup (the matched-mean twin)")
    parser.add_argument("--pid-kp", type=float, default=None,
                        help="override pid_derived's proportional gain MAGNITUDE "
                             "(default: derived by simc_pi_gains)")
    parser.add_argument("--pid-tau-i", type=float, default=None,
                        help="override pid_derived's integral time in minutes "
                             "(default: 4x the control interval, i.e. 40)")
    parser.add_argument("--dcv-steps", type=int, default=10,
                        help="steps in the DCV threshold ladder (its threshold axis is "
                             "--co2-target)")
    parser.add_argument("--plant-outdoor", type=float, default=CO2_OUTDOOR_PPM,
                        help=f"plant (archABM) background CO2 [ppm], also the day-start CO2; "
                             f"controllers are unaffected (default {CO2_OUTDOOR_PPM:g})")
    parser.add_argument("--plant-generation-lh", type=float, default=None,
                        help=f"plant occupant CO2 generation [L/h at 20 C, 0.95 atm]; controllers keep "
                             f"{CO2_PER_PERSON_LS * 3600:.2f} (default: config)")
    parser.add_argument("--controller-outdoor", type=float, default=CO2_OUTDOOR_PPM,
                        help=f"outdoor CO2 the controllers assume [ppm] (default {CO2_OUTDOOR_PPM:g}; "
                             "the informed case of the outdoor-CO2 runs)")
    parser.add_argument("--mpc-rho", type=float, default=MPC_COMFORT_PENALTY,
                        help=f"MPC comfort penalty (default {MPC_COMFORT_PENALTY:g})")
    parser.add_argument("--mpc-horizon", type=int, default=MPC_N_HORIZON,
                        help=f"MPC horizon N [steps] (default {MPC_N_HORIZON})")
    parser.add_argument("--mpc-true-occupancy", action="store_true",
                        help="MPC forecasts true current occupancy instead of the median profile")
    parser.add_argument("--stress-profile", choices=PROFILES, default=None,
                        help="force a Pistochini method-of-test profile into every room for one day")
    parser.add_argument("--rl-model", default=None,
                        help="trained policy for --arm rl_ppo (model.zip from src/simventurebench/runners/train_rl.py); the "
                             "replicate label in the results path is its directory name")
    parser.add_argument("--limit-override", action="store_true",
                        help="pid_derived with LLM-Meta's rule: maximum rate at or above the scored limit")
    parser.add_argument("--no-tracker", action="store_true",
                        help="skip the tracker row (use for smoke tests and probes)")
    parser.add_argument("--list", action="store_true", help="list the available arms and exit")
    args = parser.parse_args()

    if args.list:
        for name, spec in sorted(ARMS.items()):
            print(f"  {name:<16} tag={spec.tag:<16} -> results/{spec.subdir}")
        return
    if not args.arm:
        parser.error("--arm is required (or use --list)")

    if args.pid_dead_band > 0 and args.pid_dead_band >= CO2_SCORING_LIMIT - args.co2_target:
        parser.error(
            f"--pid-dead-band {args.pid_dead_band:g} is at or beyond the operating margin "
            f"({CO2_SCORING_LIMIT - args.co2_target:.0f} ppm): the controller would "
            f"first act at {args.co2_target + args.pid_dead_band:.0f} ppm, after the "
            "exceedance it is scored on has begun."
        )
    # A flag on an arm it does not affect would only rename the run (run_suffix).
    for flags_set, arm, names in (
            (args.pid_dead_band != 0.0 or args.pid_kp is not None or args.pid_tau_i is not None,
             "pid_derived", "--pid-dead-band, --pid-kp and --pid-tau-i"),
            (args.fixed_rate_scale != 1.0 or args.fixed_rate_ach is not None,
             "fixed_rate", "--fixed-rate-scale and --fixed-rate-ach"),
            (args.dcv_steps != 10, "linear_dcv", "--dcv-steps")):
        if flags_set and args.arm != arm:
            parser.error(f"{names} apply only to --arm {arm}")
    mpc_flags_set = (args.mpc_rho != MPC_COMFORT_PENALTY or args.mpc_horizon != MPC_N_HORIZON
                     or args.mpc_true_occupancy)
    if (args.rl_model is not None) != (args.arm == "rl_ppo"):
        parser.error("--rl-model and --arm rl_ppo go together")
    if args.stress_profile and args.days != 1:
        parser.error("--stress-profile runs exactly one day: pass --days 1")
    if args.limit_override and args.arm != "pid_derived":
        parser.error("--limit-override applies only to --arm pid_derived")
    if mpc_flags_set and args.arm != "mpc_forecast":
        parser.error("--mpc-* flags apply only to --arm mpc_forecast; on another arm they would only mislabel the run")
    global PID_DEAD_BAND, FIXED_RATE_SCALE, FIXED_RATE_ACH, DCV_N_STEPS, PID_KP, PID_TAU_I, PID_LIMIT_OVERRIDE
    global PLANT_OUTDOOR_PPM, PLANT_GENERATION_LH, CONTROLLER_OUTDOOR_PPM, MPC_RHO, MPC_HORIZON, MPC_TRUE_OCCUPANCY
    global STRESS_PROFILE, RL_MODEL_PATH, RL_REPLICATE
    PID_DEAD_BAND    = args.pid_dead_band
    FIXED_RATE_SCALE = args.fixed_rate_scale
    FIXED_RATE_ACH   = args.fixed_rate_ach
    DCV_N_STEPS      = args.dcv_steps
    PID_KP           = args.pid_kp
    PID_TAU_I        = args.pid_tau_i
    PID_LIMIT_OVERRIDE = args.limit_override
    PLANT_OUTDOOR_PPM      = args.plant_outdoor
    PLANT_GENERATION_LH    = args.plant_generation_lh
    CONTROLLER_OUTDOOR_PPM = args.controller_outdoor
    MPC_RHO                = args.mpc_rho
    MPC_HORIZON            = args.mpc_horizon
    MPC_TRUE_OCCUPANCY     = args.mpc_true_occupancy
    STRESS_PROFILE         = args.stress_profile
    if args.rl_model is not None:
        RL_MODEL_PATH = args.rl_model
        RL_REPLICATE  = Path(args.rl_model).resolve().parent.name

    run_experiment(args.arm, n_days=args.days, output_dir=args.output_dir,
                   sensor_sigma=args.sensor_sigma, co2_target=args.co2_target,
                   tracker_path=None if args.no_tracker else str(paths.TRACKER))


if __name__ == "__main__":
    main()
