"""The paper's baselines as library controllers, for ``svb.run``.

Every baseline takes the room's :class:`~simventurebench.scenario.RoomInfo` first. Those
with an operating target take an optional ``target_ppm``; None uses the scenario's. The
defaults are the paper's settings, so ``svb.run(PIDDerived)`` on the protocol days
reproduces PID-Derived's run of record byte for byte. Settings that only runs left out of
the paper varied stay available as arguments.

To change a setting, pass a factory::

    svb.run(lambda room: PIDDerived(room, tau_i=80), svb.Scenario())

MPC-Forecast needs the ``mpc`` install group and RL-PPO the ``rl`` group; both import
their libraries only when built.
"""
from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from simventurebench import paths
from simventurebench.controllers.clairvoyant import ClairvoyantController
from simventurebench.controllers.classical_controllers import (
    DCVThresholdController,
    FixedRateController,
    POnlyController,
    VentilationResetController,
)
from simventurebench.controllers.pid_controller import LimitOverride, PIDController, derived_pid, grid_gains
from simventurebench.controllers.rl_controller import RLController, ppo_policy
from simventurebench.interface import Observation
from simventurebench.protocol.config import TIMESTEP
from simventurebench.protocol.seeds import isolate_global_rng
from simventurebench.protocol.ventilation import CO2_OUTDOOR_PPM, VENT_MAX, VENT_MIN
from simventurebench.scenario import RoomInfo

#: MPC-Forecast's forecasts: the per-room median occupancy of 500 simulated days.
MPC_FORECAST_PROFILES: Path = paths.PACKAGE_DATA / "mpc_forecast_profiles.csv"
#: PID-PerRoom's gains, picked per room on days 0-49 of the protocol days.
PID_PER_ROOM_GAINS: Path = paths.PACKAGE_DATA / "pid_per_room_gains.csv"
#: RL-PPO's ten trained policies, ``policy1.zip`` to ``policy10.zip``.
RL_POLICIES: Path = paths.PACKAGE_DATA / "rl_policies"
N_RL_POLICIES = 10
MPC_FORECASTS: tuple[str, ...] = ("median", "realised")

_LOADED_POLICIES: dict[str, Any] = {}


def _target(room: RoomInfo, target_ppm: float | None) -> float:
    return room.target_ppm if target_ppm is None else target_ppm


class _Baseline:
    """A paper controller called as the paper's runner calls it: with the reading and the interval."""

    information = "sensor"
    _law: Any

    def reset(self) -> None:
        self._law.reset()

    def act(self, obs: Observation) -> float:
        return self._law(obs.co2_ppm, dt=obs.interval_min)


class FixedRate(_Baseline):
    """Fixed-Rate: the ASHRAE 62.1 design flow, constant; it has no target.

    Args:
        room: The room.
        scale: Multiplier on the design flow.
        ach: A constant mechanical rate [ACH] in place of the design flow.
    """

    def __init__(self, room: RoomInfo, scale: float = 1.0, ach: float | None = None) -> None:
        self._law = FixedRateController(room.room, scale, ach)


class POnly(_Baseline):
    """P-Only: the rate rises linearly from 0 at outdoor CO2 to the maximum at the target.

    Args:
        room: The room.
        target_ppm: Where the rate reaches its maximum [ppm].
        co2_outdoor: Outdoor CO2 the controller assumes [ppm].
    """

    def __init__(self, room: RoomInfo, target_ppm: float | None = None, co2_outdoor: float = CO2_OUTDOOR_PPM) -> None:
        self._law = POnlyController(room.room, co2_off=co2_outdoor, co2_full=_target(room, target_ppm))


class LinearDCV(_Baseline):
    """Linear-DCV: a threshold ladder from outdoor CO2 to the target.

    Args:
        room: The room.
        target_ppm: The top of the ladder [ppm].
        n_steps: Steps in the ladder.
        co2_outdoor: Outdoor CO2 the controller assumes [ppm], the bottom of the ladder.
    """

    def __init__(self, room: RoomInfo, target_ppm: float | None = None, n_steps: int = 10,
                 co2_outdoor: float = CO2_OUTDOOR_PPM) -> None:
        self._law = DCVThresholdController(room.room, co2_setpoint=_target(room, target_ppm), co2_min=co2_outdoor,
                                           n_steps=n_steps)


class VentReset(_Baseline):
    """Vent-Reset: occupants estimated from the CO2 rise, ventilated per ASHRAE 62.1.

    Args:
        room: The room.
        target_ppm: Operating target [ppm].
        co2_outdoor: Outdoor CO2 the controller assumes [ppm].
    """

    def __init__(self, room: RoomInfo, target_ppm: float | None = None, co2_outdoor: float = CO2_OUTDOOR_PPM) -> None:
        self._law = VentilationResetController(room.room, co2_target=_target(room, target_ppm),
                                               co2_outdoor=co2_outdoor)


class PIDDerived(_Baseline):
    """PID-Derived: a PI controller with gains derived by SIMC from the target and the interval.

    Args:
        room: The room.
        target_ppm: Operating target, the setpoint [ppm].
        kp_magnitude: |k_p| [ACH/ppm] in place of the derived one (0.0103 at 1000 ppm).
        tau_i: Integral time [min] in place of the derived 40 min.
        dead_band: Symmetric error dead zone [ppm]; 0 is the paper's arm.
        limit_override: Apply LLM-Rules' hard rule as well: the maximum rate whenever the
            reading is at or above the scoring limit.
        co2_outdoor: Outdoor CO2 the gain derivation assumes [ppm].
    """

    def __init__(self, room: RoomInfo, target_ppm: float | None = None, kp_magnitude: float | None = None,
                 tau_i: float | None = None, dead_band: float = 0.0, limit_override: bool = False,
                 co2_outdoor: float = CO2_OUTDOOR_PPM) -> None:
        pid = derived_pid(_target(room, target_ppm), kp_magnitude, tau_i, dead_band, co2_outdoor)
        self._law = LimitOverride(pid) if limit_override else pid


class PIDPerRoom(_Baseline):
    """PID-PerRoom: a PID with gains picked per room from the PID gain grid.

    The shipped gains were picked on days 0-49 of the protocol days, as the paper uses
    them on the further day sets. On the protocol days, days 0-49 are therefore
    in-sample; the paper's own row there is a cross-fit (each half scored with the gains
    picked on the other half).

    Args:
        room: The room.
        gains: ``(tau_i [min], |k_p| [ACH/ppm], kd_mode)`` for this room, ``kd_mode`` being
            ``"kd_ratio"`` or ``"kd_zero"``. None uses the shipped pick for the room.
        target_ppm: Operating target, the setpoint [ppm].
    """

    def __init__(self, room: RoomInfo, gains: tuple[float, float, str] | None = None,
                 target_ppm: float | None = None) -> None:
        tau_i, kp_magnitude, kd_mode = _per_room_gains()[room.room] if gains is None else gains
        kp, ki, kd = grid_gains(tau_i, kp_magnitude, kd_mode)
        self._law = PIDController(kp=kp, ki=ki, kd=kd, setpoint=_target(room, target_ppm))


class OccupancyAware(_Baseline):
    """Occupancy-Aware: the reference. It reads the true CO2 and the true head count.

    Args:
        room: The room.
        target_ppm: Operating target [ppm].
        co2_outdoor: Outdoor CO2 the controller assumes [ppm].
    """

    information = "true_state"

    def __init__(self, room: RoomInfo, target_ppm: float | None = None, co2_outdoor: float = CO2_OUTDOOR_PPM) -> None:
        self._law = ClairvoyantController(room.volume_m3, _target(room, target_ppm), TIMESTEP, co2_outdoor=co2_outdoor)

    def act(self, obs: Observation) -> float:
        return self._law(obs.co2_ppm, obs.occupants)


class MPCForecast(_Baseline):
    """MPC-Forecast: model-predictive control on a forecast of the room's occupancy.

    Needs the ``mpc`` install group (do-mpc, CasADi).

    Args:
        room: The room.
        target_ppm: Operating target, the setpoint [ppm].
        rho: Comfort penalty. None is the paper's 100.
        horizon: Prediction horizon [steps]. None is the paper's 4.
        forecast: ``"median"``, the per-room median occupancy of 500 simulated days, or
            ``"realised"``, the true current head count held over the horizon. The second
            declares the ``"sensor+occupancy"`` information level.
        co2_outdoor: Outdoor CO2 the model assumes [ppm].
        day_start_ppm: The CO2 the model starts each day from [ppm]. None takes
            ``co2_outdoor``, which is the plant's starting CO2 unless the scenario
            changes ``plant_outdoor_ppm``; the paper's runner gives the plant's value.
    """

    def __init__(self, room: RoomInfo, target_ppm: float | None = None, rho: float | None = None,
                 horizon: int | None = None, forecast: str = "median", co2_outdoor: float = CO2_OUTDOOR_PPM,
                 day_start_ppm: float | None = None) -> None:
        if forecast not in MPC_FORECASTS:
            raise ValueError(f"forecast must be one of {MPC_FORECASTS}, got {forecast!r}")
        from simventurebench.controllers.mpc_controller import (
            MPC_COMFORT_PENALTY,
            MPC_N_HORIZON,
            MPCController,
        )

        self.realised = forecast == "realised"
        self.information = "sensor+occupancy" if self.realised else "sensor"
        self.day_start_ppm = day_start_ppm
        self._law = MPCController(
            room_id=room.room, volume=room.volume_m3, occ_profile=_mpc_profiles()[room.room],
            co2_setpoint=_target(room, target_ppm),
            comfort_penalty=MPC_COMFORT_PENALTY if rho is None else rho,
            vent_limits=(VENT_MIN, VENT_MAX),
            n_horizon=MPC_N_HORIZON if horizon is None else horizon,
            t_step=TIMESTEP, co2_outdoor=co2_outdoor)

    def reset(self) -> None:
        self._law.reset(self.day_start_ppm)

    def act(self, obs: Observation) -> float:
        if self.realised:
            return self._law(obs.co2_ppm, obs.minute, obs.occupants)
        return self._law(obs.co2_ppm, obs.minute)


class PolicyController(_Baseline):
    """Any policy on RL-PPO's observation, from any RL library; RL-PPO is one case of it.

    The policy sees five float32 values each control step (built by
    :class:`simventurebench.controllers.rl_controller.ObservationTracker`):

    0. ``(co2 - target) / 800``: the reading against the target;
    1. ``(target - co2_outdoor) / 800``: the target's height above outdoor CO2;
    2. ``trend / 100``: the change since the last reading [ppm], 0 on the first step;
    3. ``previous rate / 4``: its own previous rate [ACH], 0 on the first step;
    4. ``(minute - 480) / 540``: the time of day, 0 at 08:00 and 1 at 17:00.

    It returns the index of a level, 0-16, for 0, 0.25, ..., 4 ACH. Train one on
    :class:`simventurebench.controllers.rl_env.TrainingEnv` (Gymnasium id
    ``SimVentureBench/Ventilation-v0``), which builds the same observation.

    Args:
        room: The room.
        policy: The observation -> a level index, e.g. ``lambda o: int(net(o).argmax())``.
        target_ppm: Operating target the policy is asked to track [ppm].
        co2_outdoor: Outdoor CO2 the controller assumes [ppm].
    """

    def __init__(self, room: RoomInfo, policy: Callable[[np.ndarray], Any], target_ppm: float | None = None,
                 co2_outdoor: float = CO2_OUTDOOR_PPM) -> None:
        self._law = RLController(policy, _target(room, target_ppm), co2_outdoor=co2_outdoor)

    def act(self, obs: Observation) -> float:
        return self._law(obs.co2_ppm, obs.minute)


class RLPPO(PolicyController):
    """RL-PPO: a policy trained with PPO; it observes CO2, the target and the time, never occupants.

    Needs the ``rl`` install group (torch, stable-baselines3, gymnasium).

    Args:
        room: The room.
        policy: One of the paper's ten policies, 1-10, or the path of a stable-baselines3
            PPO ``.zip`` trained on the same observation.
        target_ppm: Operating target the policy is asked to track [ppm].
        co2_outdoor: Outdoor CO2 the controller assumes [ppm].
    """

    def __init__(self, room: RoomInfo, policy: int | str | Path = 1, target_ppm: float | None = None,
                 co2_outdoor: float = CO2_OUTDOOR_PPM) -> None:
        super().__init__(room, ppo_policy(_load_policy(policy)), target_ppm, co2_outdoor)


@cache
def _mpc_profiles() -> dict[int, np.ndarray]:
    table = pd.read_csv(MPC_FORECAST_PROFILES, index_col="room")
    return {int(room): row.to_numpy(dtype=float) for room, row in table.iterrows()}


@cache
def _per_room_gains() -> dict[int, tuple[float, float, str]]:
    picks = pd.read_csv(PID_PER_ROOM_GAINS)
    return {int(p.room): (float(p.tau_i_min), float(p.kp_magnitude), str(p.kd_mode)) for p in picks.itertuples()}


def _load_policy(policy: int | str | Path) -> Any:
    """A loaded PPO policy, shared by every room and run that names the same file."""
    if isinstance(policy, int) and not 1 <= policy <= N_RL_POLICIES:
        raise ValueError(f"policy must be 1-{N_RL_POLICIES} or a path, got {policy}")
    path = RL_POLICIES / f"policy{policy}.zip" if isinstance(policy, int) else Path(policy)
    key = str(path.resolve())
    if key not in _LOADED_POLICIES:
        from stable_baselines3 import PPO

        # PPO.load re-seeds the global RNG with the training seed; the guard keeps the
        # day's occupants as they were.
        with isolate_global_rng():
            _LOADED_POLICIES[key] = PPO.load(path, device="cpu")
    return _LOADED_POLICIES[key]
