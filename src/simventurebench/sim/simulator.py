"""Clean archABM simulation wrapper for step-by-step controller evaluation.

No Gymnasium/RL dependencies.  After each call to ``step()`` the simulator
exposes the current state via plain attributes (``co2``, ``people``,
``volume``, ``time_of_day``, ``day``).  Pass only the *mechanical*
ventilation rate [ACH] to ``step()``; natural ventilation is added
internally (see ``simventurebench.protocol.ventilation.NATURAL_VENT_ACH``).

**1. Single room** — one ``BuildingSimulator(rooms=<id>)`` instance.
State attributes (``co2``, ``people``, ``volume``) are plain scalars::

    from simventurebench.sim.simulator import BuildingSimulator
    from simventurebench.protocol.ventilation import CO2_SCORING_LIMIT

    KP      = 0.005   # proportional gain [ACH / ppm]
    MAX_ACH = 5.0

    sim = BuildingSimulator(rooms=1)
    sim.reset()

    for day in range(N_DAYS):
        while not sim.day_complete:
            if sim.in_working_hours:
                error = sim.co2 - CO2_SCORING_LIMIT
                vent  = max(0.0, min(KP * error, MAX_ACH))
            else:
                vent = 0.0
            sim.step(vent)
        sim.next_day()

**2. For-loop** — one independent ``BuildingSimulator`` per room.
Each room gets its own agent population; there is no shared occupancy.
Simpler to set up and matches the original per-room script::

    from simventurebench.sim.simulator import BuildingSimulator
    from simventurebench.protocol.config import ROOMS
    from simventurebench.protocol.ventilation import CO2_SCORING_LIMIT

    results = {}
    for room in ROOMS:
        sim = BuildingSimulator(rooms=room)
        sim.reset()

        co2_log = []
        for day in range(N_DAYS):
            while not sim.day_complete:
                if sim.in_working_hours:
                    vent = max(0.0, min(0.005 * (sim.co2 - CO2_SCORING_LIMIT), 5.0))
                else:
                    vent = 0.0
                sim.step(vent)
                co2_log.append(sim.co2)
            sim.next_day()
        results[room] = co2_log

**3. Multi-room** — ``BuildingSimulator(rooms=[...])`` controls several
rooms inside a single simulation with shared occupancy.  State attributes
become ``dict[int, ...]`` keyed by room ID, and ``step()`` takes a dict::

    from simventurebench.sim.simulator import BuildingSimulator
    from simventurebench.protocol.config import ROOMS
    from simventurebench.protocol.ventilation import CO2_SCORING_LIMIT

    sim = BuildingSimulator(rooms=ROOMS)
    sim.reset()

    for day in range(N_DAYS):
        while not sim.day_complete:
            if sim.in_working_hours:
                actions = {
                    r: max(0.0, min(0.005 * (sim.co2[r] - CO2_SCORING_LIMIT), 5.0))
                    for r in ROOMS
                }
            else:
                actions = {r: 0.0 for r in ROOMS}
            sim.step(actions)   # dict[room_id -> mechanical ACH]
        sim.next_day()
"""
from __future__ import annotations

from simventurebench import paths
import copy
import json
import sys
from dataclasses import dataclass
from pathlib import Path


from simventurebench.sim.archabm.engine import Engine  # noqa: E402
from simventurebench.protocol.config import CONFIG  # noqa: E402
from simventurebench.protocol.ventilation import (  # noqa: E402
    CO2_OUTDOOR_PPM,
    CO2_PER_PERSON_LS,
    NATURAL_VENT_ACH,
    WH_END,
    WH_START,
)

MINUTES_PER_DAY: int = 1440

_DEFAULT_CONFIG = paths.BUILDING_CONFIG

ConfigSource = str | Path | dict | None


def plant_config(outdoor_ppm: float = CO2_OUTDOOR_PPM, generation_lh: float | None = None) -> ConfigSource:
    """The archABM config with the plant overrides applied.

    The overrides reach the plant only; controllers keep their own assumptions. Returns
    :data:`CONFIG` untouched when no override is set, so default runs load the config
    exactly as before.

    Args:
        outdoor_ppm: archABM's ``CO2_background``, and with it the CO2 every simulated
            day starts from.
        generation_lh: Occupant CO2 generation [L/h at 20 C, 0.95 atm], in the units of
            ``CO2_PER_PERSON_LS * 3600`` (nominal 20.33). None keeps the config's.
    """
    if outdoor_ppm == CO2_OUTDOOR_PPM and generation_lh is None:
        return CONFIG
    config = json.loads(Path(CONFIG or _DEFAULT_CONFIG).read_text())
    colorado = config["options"]["model_parameters"]["Colorado"]
    colorado["CO2_background"] = outdoor_ppm
    if generation_lh is not None:
        # archABM scales its configured emission by the same 20 C / 0.95 atm factor
        # that CO2_PER_PERSON_LS carries, so dividing by it recovers the config value.
        delivered_per_configured = CO2_PER_PERSON_LS / colorado["CO2_emission_person"]
        colorado["CO2_emission_person"] = generation_lh / 3600.0 / delivered_per_configured
    return config


@dataclass(frozen=True)
class SimState:
    """Immutable snapshot of one room's state returned by step() / reset()."""
    co2: float
    people: int
    volume: float
    time_of_day: int
    day: int


class BuildingSimulator:
    """Step-by-step archABM wrapper for PID / MPC controller evaluation.

    Supports controlling one or multiple rooms within a single simulation.
    When a single room ID is passed, state attributes (``co2``, ``people``,
    ``volume``) are plain scalars.  When a list of rooms is passed they become
    ``dict[int, ...]`` keyed by room ID.

    Natural ventilation (``NATURAL_VENT_ACH``) is added internally on every
    step.  Pass only the *mechanical* ventilation component to ``step()``.
    """

    def __init__(
        self,
        config: ConfigSource = None,
        rooms: int | list[int] = 1,
        timestep: int = 1,
        legacy_feedback: bool = False,
    ) -> None:
        """
        Args:
            config:          JSON file path (str / Path), raw config dict, or
                             None to use the default config_min_RL.json.
            rooms:           Room ID (1-indexed) or list of room IDs to control.
            timestep:        Simulation step size in minutes.
            legacy_feedback: If True, CO2 and occupancy are read *before*
                             advancing the simulation (matching the original
                             RL environment's 1-step measurement lag).  Use only when
                             reproducing old PID / MPC results.
        """
        self._config_source: ConfigSource = config or _DEFAULT_CONFIG
        self._config_cache: dict | None = None
        self._single_room = isinstance(rooms, int)
        self._room_ids: list[int] = [rooms] if self._single_room else list(rooms)
        self.timestep = timestep
        self.legacy_feedback = legacy_feedback

        self.time_of_day: int = 0
        self.day: int = 0
        self._simulation: Engine | None = None
        self._place_by_id: dict[int, object] = {}

        # Populated on reset(); type depends on single vs. multi-room.
        self.co2: float | dict[int, float] = CO2_OUTDOOR_PPM
        self.people: int | dict[int, int] = 0
        self.volume: float | dict[int, float] = 0.0

    @property
    def rooms(self) -> list[int]:
        """Room IDs being controlled."""
        return list(self._room_ids)

    # ------------------------------------------------------------------ #
    # Public interface                                                     #
    # ------------------------------------------------------------------ #

    def reset(self) -> SimState | dict[int, SimState]:
        """Full reset: rebuild the simulation and start from outdoor CO2.

        The day counter resets to 0.  Call this once before a new experiment.
        """
        config = self._load_config()
        self._apply_engine_options(config)
        self._simulation = Engine(config)
        self._simulation.setup()
        self._build_place_index()

        self.time_of_day = 0
        self.day = 0
        self._sync_volumes()
        self._write_co2({r: self._background_ppm(config) for r in self._room_ids})
        self._write_people({r: 0 for r in self._room_ids})

        return self._snapshot()

    def step(
        self, ventilation_ach: float | dict[int, float]
    ) -> SimState | dict[int, SimState]:
        """Advance the simulation by one timestep.

        Args:
            ventilation_ach: Mechanical ventilation rate [ACH].
                Single-room mode: a plain float (e.g. ``0.5``).
                Multi-room mode:  a dict mapping room ID → ACH
                (e.g. ``{1: 0.5, 9: 1.2}``).  Rooms omitted from the dict
                keep their previous ventilation rate unchanged.

        Returns:
            Single-room: SimState.
            Multi-room:  dict[room_id, SimState].
        """
        vent_map = self._normalise_vent_input(ventilation_ach)

        for rid, ach in vent_map.items():
            self._place(rid).params.ventilation = round(
                ach + NATURAL_VENT_ACH, 4
            )

        if self.legacy_feedback:
            self._read_state_from_sim()

        # Process every event AT the target time too, not just the first one. The rooms'
        # per-minute updates share that timestamp; stopping at the first left them
        # pending, so each read was one minute stale and the next action was applied
        # to the minute before it was chosen (found 2026-09-16, tests/test_plant_physics.py).
        target_time = self.time_of_day + self.timestep
        env = self._simulation.env
        while env.peek() <= target_time:
            env.step()
        if env.now < target_time:
            env.run(until=target_time)
        self.time_of_day = int(env.now)

        if not self.legacy_feedback:
            self._read_state_from_sim()

        return self._snapshot()

    def next_day(
        self, carry_co2: bool = False
    ) -> SimState | dict[int, SimState]:
        """Advance to a new simulated day and reinitialise the simulation.

        By default CO2 resets to the plant's configured background (outdoor) CO2.
        Set ``carry_co2=True`` to preserve end-of-day CO2.
        """
        config = self._load_config()
        co2_map = (
            self._current_co2_map()
            if carry_co2
            else {r: self._background_ppm(config) for r in self._room_ids}
        )

        self._apply_engine_options(config)
        self._simulation = Engine(config)
        self._simulation.setup()
        self._build_place_index()

        for rid, co2_val in co2_map.items():
            self._place(rid).CO2_level = co2_val

        self.time_of_day = 0
        self.day += 1
        self._write_co2(co2_map)
        self._write_people({r: 0 for r in self._room_ids})

        return self._snapshot()

    @property
    def in_working_hours(self) -> bool:
        """True when the current time falls within 08:00 – 17:00."""
        return WH_START <= self.time_of_day <= WH_END

    @property
    def day_complete(self) -> bool:
        """True when the current day has run all 1440 minutes."""
        return self.time_of_day >= MINUTES_PER_DAY

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _load_config(self) -> dict:
        if isinstance(self._config_source, dict):
            return copy.deepcopy(self._config_source)
        if self._config_cache is None:
            self._config_cache = json.loads(
                Path(self._config_source).read_text()
            )
        return copy.deepcopy(self._config_cache)

    @staticmethod
    def _background_ppm(config: dict) -> float:
        """The plant's own background CO2, which every day starts from.

        Read from the config rather than :data:`CO2_OUTDOOR_PPM` so the two cannot
        disagree: the first outdoor-CO2 run moved only the plant's background and
        started every day 85 ppm below equilibrium.
        """
        options = config["options"]
        return float(options["model_parameters"][options["model"]]["CO2_background"])

    @staticmethod
    def _apply_engine_options(config: dict) -> None:
        config["options"].update({
            "CO2_only": True,
            "ignore_low": True,
            "Place_only": True,
            "save_csv": False,
        })

    def _build_place_index(self) -> None:
        """Snapshot place objects by their stable ``.id`` attribute.

        actions.find_place() shuffles db.places in-place on every call,
        so list-index access is unreliable after the first simulation step.
        """
        self._place_by_id = {p.id: p for p in self._simulation.db.places}

    def _place(self, room_id: int):
        return self._place_by_id[room_id]

    def _normalise_vent_input(
        self, v: float | dict[int, float]
    ) -> dict[int, float]:
        if isinstance(v, dict):
            return v
        if self._single_room:
            return {self._room_ids[0]: float(v)}
        raise TypeError(
            "Multi-room mode requires a dict {room_id: ach}, got scalar."
        )

    def _sync_volumes(self) -> None:
        vols = {}
        for rid in self._room_ids:
            p = self._place(rid)
            vols[rid] = p.params.area * p.params.height
        self.volume = vols[self._room_ids[0]] if self._single_room else vols

    def _read_state_from_sim(self) -> None:
        co2_map = {}
        ppl_map = {}
        for rid in self._room_ids:
            p = self._place(rid)
            co2_map[rid] = p.CO2_level
            ppl_map[rid] = p.num_people
        self._write_co2(co2_map)
        self._write_people(ppl_map)

    def _write_co2(self, co2_map: dict[int, float]) -> None:
        self.co2 = co2_map[self._room_ids[0]] if self._single_room else co2_map

    def _write_people(self, ppl_map: dict[int, int]) -> None:
        self.people = ppl_map[self._room_ids[0]] if self._single_room else ppl_map

    def _current_co2_map(self) -> dict[int, float]:
        if self._single_room:
            return {self._room_ids[0]: self.co2}
        return dict(self.co2)

    def _snapshot(self) -> SimState | dict[int, SimState]:
        if self._single_room:
            return SimState(
                co2=self.co2,
                people=self.people,
                volume=self.volume,
                time_of_day=self.time_of_day,
                day=self.day,
            )
        return {
            rid: SimState(
                co2=self.co2[rid],
                people=self.people[rid],
                volume=self.volume[rid],
                time_of_day=self.time_of_day,
                day=self.day,
            )
            for rid in self._room_ids
        }
