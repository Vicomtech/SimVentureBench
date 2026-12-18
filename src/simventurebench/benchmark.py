"""Score a controller: the day loop, its result, and saved runs.

:func:`run` follows the classical runner's day loop (:mod:`simventurebench.runners.classical`)
step for step, so a baseline run through it writes the same bytes as its run of record.

# shortcut: two day loops, the paper runners' and this one. A test runs both on the same
# controllers and checks they agree; after submission the paper runners move onto this loop.
"""
from __future__ import annotations

import json
import numbers
import time
from dataclasses import asdict, dataclass, field, fields
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from simventurebench.analysis.kpi import compute_daily_kpis, compute_kpis
from simventurebench.analysis.logger import ExperimentLogger
from simventurebench.interface import DayRecord, Observation, information_level, snap
from simventurebench.protocol.building import ROOM_DESIGN
from simventurebench.protocol.config import ROOM_NAMES, TIMESTEP
from simventurebench.protocol.seeds import isolate_global_rng, seed_day
from simventurebench.protocol.sensor_noise import NIGHTLY_NOISE_SEED, NoisySensor
from simventurebench.protocol.stress_profiles import force_profile
from simventurebench.protocol.ventilation import CO2_SCORING_LIMIT, VENT_MAX, VENT_MIN
from simventurebench.scenario import RoomInfo, Scenario
from simventurebench.sim.simulator import BuildingSimulator, plant_config

#: The run's description, written beside its CSV files by :meth:`Result.save`.
RUN_FILE = "run.json"
#: The three traces of a run, each saved as ``<name>_<trace>.csv``.
TRACES: tuple[str, ...] = ("co2", "actions", "people")
#: A rate closer than this to one of the 17 levels counts as on that level [ACH].
LEVEL_TOLERANCE_ACH = 1e-9


@dataclass(frozen=True)
class Result:
    """One run: its traces, and how it was made.

    The traces have the layout of the paper's run files: one row per (room, day), one
    column per 10 min of the day (minute 10, 20, ..., 1440).

    Attributes:
        name: The run's label, also the prefix of its saved files.
        scenario: The scenario it ran under.
        controller: The controller's class, as ``module.QualifiedName``.
        information: The controller's information level.
        off_level_share: Share of the controller's rates that lie between the 17 levels.
        elapsed_s: Wall-clock time of the run [s].
        co2: True CO2 [ppm].
        actions: Mechanical ventilation applied [ACH].
        people: Occupants.
    """

    name: str
    scenario: Scenario
    controller: str
    information: str
    off_level_share: float
    elapsed_s: float
    co2: pd.DataFrame = field(repr=False)
    actions: pd.DataFrame = field(repr=False)
    people: pd.DataFrame = field(repr=False)

    def kpis(self) -> pd.DataFrame:
        """Per-room KPIs, means over the days with their 95 % intervals (``compute_kpis``)."""
        per_room, _ = compute_kpis({self.name: (self.co2, self.actions, self.people)})
        return per_room.droplevel("run")

    def save(self, folder: str | Path, overwrite: bool = False) -> Path:
        """Write the paper's file layout, ``<name>_co2.csv`` and so on, plus ``run.json``.

        A folder holds one run: one that already has a ``run.json`` is refused, as the paper's
        runners refuse a saved run, unless ``overwrite`` is True.
        """
        path = Path(folder)
        if (path / RUN_FILE).exists() and not overwrite:
            raise FileExistsError(f"{path} already holds a run; save elsewhere, or pass overwrite=True")
        path.mkdir(parents=True, exist_ok=True)
        for trace in TRACES:
            getattr(self, trace).to_csv(path / f"{self.name}_{trace}.csv")
        description = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in TRACES}
        description["scenario"] = asdict(self.scenario)
        description["package_version"] = _package_version()
        (path / RUN_FILE).write_text(json.dumps(description, indent=2) + "\n")
        return path


def load(folder: str | Path) -> Result:
    """Read back a run written by :meth:`Result.save`."""
    path = Path(folder)
    description = json.loads((path / RUN_FILE).read_text())
    description.pop("package_version", None)
    description["scenario"] = Scenario(**description["scenario"])
    traces = {trace: _read_trace(path / f"{description['name']}_{trace}.csv") for trace in TRACES}
    return Result(**description, **traces)


def run(factory: Callable[[RoomInfo], Any], scenario: Scenario = Scenario(),
        name: str | None = None) -> Result:
    """Run a controller over a scenario's days and rooms.

    Args:
        factory: Builds one controller per room from its :class:`RoomInfo`: the
            controller's class, or any callable. See :mod:`simventurebench.interface`.
        scenario: The days, rooms, target, sensor and plant.
        name: The run's label and file prefix. Defaults to the controller's class name.

    Returns:
        The run's traces and description. Nothing is written to disk.

    Raises:
        ValueError: A controller returned a rate that is not a number within 0-4 ACH
            (the message names the room, day and minute), the rooms' controllers
            declare different information levels, or ``name`` is not a file prefix.
    """
    started = time.perf_counter()
    rooms = list(scenario.rooms)
    sim = BuildingSimulator(config=plant_config(scenario.plant_outdoor_ppm, scenario.plant_generation_lh),
                            rooms=rooms, timestep=TIMESTEP)
    logger = ExperimentLogger(rooms=rooms, n_days=scenario.days, timestep=TIMESTEP)
    sensor = NoisySensor(sigma_ppm=scenario.sensor_noise_ppm)
    nightly_sensor = NoisySensor(sigma_ppm=scenario.sensor_noise_ppm, seed=NIGHTLY_NOISE_SEED)

    seed_day(0, scenario.seed_list)
    sim.reset()
    if scenario.stress_profile:
        force_profile(sim, scenario.stress_profile)
    infos, controllers = _build(factory, sim, scenario)
    level = _common_level(controllers)
    name = name or type(controllers[rooms[0]]).__name__
    if Path(name).name != name:
        raise ValueError(f"name {name!r} must be usable as a file prefix")
    learners = [r for r in rooms if hasattr(controllers[r], "end_of_day")]
    rates: list[Any] = []

    for day in range(scenario.days):
        with isolate_global_rng():
            for controller in controllers.values():
                if hasattr(controller, "reset"):
                    controller.reset()
        rates += _run_day(sim, sensor, logger, controllers, infos, day, level)
        if learners:
            records = _day_records(logger, day, infos, nightly_sensor)
            with isolate_global_rng():
                for r in learners:
                    controllers[r].end_of_day(records[r])
        if day + 1 < scenario.days:
            seed_day(day + 1, scenario.seed_list)
            sim.next_day()

    controller_class = type(controllers[rooms[0]])
    return Result(name=name, scenario=scenario,
                  controller=f"{controller_class.__module__}.{controller_class.__qualname__}",
                  information=level, off_level_share=_off_level_share(rates),
                  elapsed_s=time.perf_counter() - started,
                  co2=logger.co2, actions=logger.actions, people=logger.people)


def _build(factory: Callable[[RoomInfo], Any], sim: BuildingSimulator,
           scenario: Scenario) -> tuple[dict[int, RoomInfo], dict[int, Any]]:
    """Each room's description, and its controller built from it."""
    infos = {r: RoomInfo(r, ROOM_NAMES[r], sim.volume[r], ROOM_DESIGN[r].design_occupancy, scenario.target_ppm)
             for r in scenario.rooms}
    # Every build, reset and call is shielded: the occupants are drawn from the global
    # `random` as the plant steps, so a controller drawing from it would unpair the run.
    with isolate_global_rng():
        controllers = {r: factory(infos[r]) for r in scenario.rooms}
    return infos, controllers


def _run_day(sim: BuildingSimulator, sensor: NoisySensor, logger: ExperimentLogger,
             controllers: dict[int, Any], infos: dict[int, RoomInfo], day: int, level: str) -> list[Any]:
    """Step the plant through one day, as the classical runner does; returns the rates chosen."""
    chosen = []
    while not sim.day_complete:
        if sim.in_working_hours:
            readings = sensor.read(sim.co2)
            with isolate_global_rng():
                vent = {r: _act(c, _observe(sim, readings, r, infos[r], day, level)) for r, c in controllers.items()}
            chosen += vent.values()
        else:
            vent = {r: 0.0 for r in controllers}
        sim.step(vent)
        logger.record(sim.day, sim.time_of_day, sim.co2, vent, sim.people)
    return chosen


def _off_level_share(rates: list[Any]) -> float:
    off_level = sum(abs(rate - snap(rate)) > LEVEL_TOLERANCE_ACH for rate in rates)
    return off_level / len(rates) if rates else 0.0


def _common_level(controllers: dict[int, Any]) -> str:
    levels = {information_level(controller) for controller in controllers.values()}
    if len(levels) > 1:
        raise ValueError(f"the rooms' controllers declare different information levels: {sorted(levels)}")
    return levels.pop()


def _observe(sim: BuildingSimulator, readings: dict[int, float], room: int, info: RoomInfo,
             day: int, level: str) -> Observation:
    """What a controller at ``level`` is shown, as the classical runner's call shapes give it."""
    return Observation(
        co2_ppm=sim.co2[room] if level == "true_state" else readings[room],
        minute=sim.time_of_day, day=day, room=info, interval_min=TIMESTEP,
        target_ppm=info.target_ppm, limit_ppm=CO2_SCORING_LIMIT,
        occupants=None if level == "sensor" else sim.people[room])


def _act(controller: Any, obs: Observation) -> Any:
    """The controller's rate, checked but passed on unchanged, as the classical runner does."""
    rate = controller.act(obs)
    if not isinstance(rate, numbers.Real) or not VENT_MIN <= rate <= VENT_MAX:
        raise ValueError(f"room {obs.room.room}, day {obs.day}, minute {obs.minute}: "
                         f"{type(controller).__name__}.act returned {rate!r}; a rate must be "
                         f"a number from {VENT_MIN:g} to {VENT_MAX:g} ACH (svb.snap rounds to a level)")
    return rate


def _day_records(logger: ExperimentLogger, day: int, infos: dict[int, RoomInfo],
                 nightly_sensor: NoisySensor) -> dict[int, DayRecord]:
    """Each room's day as LLM-Tuner is shown it: readings drawn per room, in room order."""
    records = {}
    for r, info in infos.items():
        co2_wh, ach_wh, minutes = logger.working_hours_arrays(r, day)
        seen = nightly_sensor.read(dict(enumerate(co2_wh)))
        readings = np.fromiter(seen.values(), float, len(seen))
        records[r] = DayRecord(day=day, room=info, minutes=minutes, readings_ppm=readings, actions_ach=ach_wh,
                               kpis=compute_daily_kpis(readings, ach_wh, TIMESTEP, info.volume_m3))
    return records


def _read_trace(csv: Path) -> pd.DataFrame:
    frame = pd.read_csv(csv, index_col=[0, 1], header=0)
    frame.columns = frame.columns.astype(int)
    return frame


def _package_version() -> str:
    try:
        return version("simventurebench")
    except PackageNotFoundError:  # run from a source tree that was never installed
        return "unknown"
