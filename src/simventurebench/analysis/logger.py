"""Logging helper for archABM control experiments.

Records per-room, per-day, per-minute CO2, ventilation actions, and occupancy
into pandas DataFrames, producing CSVs that match the existing experiment
format::

    rows:    MultiIndex (room, day)
    columns: simulated minute within the day  (1 – 1440)

Integrates directly with BuildingSimulator: both single-room (scalar) and
multi-room (dict) interfaces are accepted by record().

Single-room example::

    logger = ExperimentLogger(rooms=1, n_days=N_DAYS)

    for day in range(N_DAYS):
        while not sim.day_complete:
            vent = controller(sim.co2, sim.people, sim.time_of_day)
            sim.step(vent)
            logger.record(sim.day, sim.time_of_day, sim.co2, vent, sim.people)
        sim.next_day()

    logger.save("results/mpc_forecast_run", prefix="mpc_forecast_")

Multi-room example::

    logger = ExperimentLogger(rooms=[1, 9, 14], n_days=N_DAYS)

    for day in range(N_DAYS):
        while not sim.day_complete:
            actions = {r: ctrl[r](sim.co2[r]) for r in sim.rooms}
            sim.step(actions)
            logger.record(sim.day, sim.time_of_day, sim.co2, actions, sim.people)
        sim.next_day()

    logger.save("results/mpc_forecast_run", prefix="mpc_forecast_")
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from simventurebench.protocol.ventilation import CO2_SCORING_LIMIT, WH_START, WH_END


def saved_run(output_dir: str | Path, prefix: str) -> Path | None:
    """The CO2 file of a run already saved in ``output_dir`` under ``prefix``, if any."""
    co2 = Path(output_dir) / f"{prefix}co2.csv"
    return co2 if co2.exists() else None


def add_overwrite_flag(parser: argparse.ArgumentParser) -> None:
    """Add ``--overwrite``, the flag :func:`refuse_overwrite` reads."""
    parser.add_argument("--overwrite", action="store_true",
                        help="replace a run already saved in the results directory")


def refuse_overwrite(output_dir: str | Path, prefix: str, overwrite: bool) -> None:
    """Stop before a run starts over a saved one.

    LLM runs are not byte-reproducible, so a saved run is the only record of
    itself; a bare or mistyped invocation must not replace it.

    Args:
        output_dir: Results directory the run is about to write.
        prefix: The run's file prefix, e.g. ``"llm_lessons_"``.
        overwrite: True when the caller passed ``--overwrite``.
    """
    saved = saved_run(output_dir, prefix)
    if saved is not None and not overwrite:
        sys.exit(f"{saved} already holds a run; pass --output-dir for a new one, "
                 f"or --overwrite to replace it")


class ExperimentLogger:
    """Collects CO2, ventilation actions, and occupancy during a control run.

    Attributes:
        co2     -- DataFrame (room × day) × minute  [ppm]
        actions -- DataFrame (room × day) × minute  [mechanical ACH]
        people  -- DataFrame (room × day) × minute  [occupant count]
    """

    def __init__(
        self,
        rooms: int | list[int],
        n_days: int,
        timestep: int = 1,
    ) -> None:
        """
        Args:
            rooms:    Room ID or list of room IDs — must match the simulator.
            n_days:   Total number of simulated days.
            timestep: Simulation step size in minutes; sets column granularity.
        """
        self._rooms: list[int] = [rooms] if isinstance(rooms, int) else list(rooms)
        minutes = list(range(timestep, 1441, timestep))
        index = pd.MultiIndex.from_product(
            [self._rooms, range(n_days)], names=["room", "day"]
        )
        self.co2     = pd.DataFrame(index=index, columns=minutes, dtype=float)
        self.actions = pd.DataFrame(index=index, columns=minutes, dtype=float)
        self.people  = pd.DataFrame(index=index, columns=minutes, dtype=float)

    @classmethod
    def merge(cls, loggers: list[ExperimentLogger]) -> ExperimentLogger:
        """Combine per-room loggers into one by concatenating their DataFrames."""
        instance = object.__new__(cls)
        instance._rooms  = [r for lg in loggers for r in lg._rooms]
        instance.co2     = pd.concat([lg.co2     for lg in loggers])
        instance.actions = pd.concat([lg.actions for lg in loggers])
        instance.people  = pd.concat([lg.people  for lg in loggers])
        return instance

    def record(
        self,
        day: int,
        minute: int,
        co2: float | dict[int, float],
        action: float | dict[int, float],
        people: int | dict[int, int],
    ) -> None:
        """Record one timestep of data for all tracked rooms.

        Args:
            day:    Simulation day index (pass sim.day).
            minute: Minute within the day (pass sim.time_of_day after step).
            co2:    CO2 concentration [ppm].  Scalar (single room) or dict.
            action: Mechanical ventilation applied [ACH].  Scalar or dict.
            people: Occupant count.  Scalar or dict.
        """
        co2_map    = self._to_dict(co2)
        action_map = self._to_dict(action)
        people_map = self._to_dict(people)

        for rid in self._rooms:
            key = (rid, day)
            self.co2.at[key, minute]     = round(float(co2_map[rid]), 2)
            self.actions.at[key, minute] = round(float(action_map[rid]), 6)
            self.people.at[key, minute]  = float(people_map[rid])

    def save(self, output_dir: str | Path, prefix: str = "") -> None:
        """Write all DataFrames to CSV.

        Args:
            output_dir: Directory to write into (created if it does not exist).
            prefix:     Optional filename prefix, e.g. ``"mpc_forecast_"`` produces
                        ``mpc_forecast_co2.csv``, ``mpc_forecast_actions.csv``, ``mpc_forecast_people.csv``.
        """
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        self.co2.to_csv(path / f"{prefix}co2.csv")
        self.actions.to_csv(path / f"{prefix}actions.csv")
        self.people.to_csv(path / f"{prefix}people.csv")

    def print_summary(
        self,
        wh_start: int = WH_START,
        wh_end: int = WH_END,
    ) -> None:
        """Print working-hours CO2 statistics to stdout.

        Args:
            wh_start: Working hours start minute (default 480 = 08:00).
            wh_end:   Working hours end minute (default 1020 = 17:00).
        """
        wh_cols = [c for c in self.co2.columns if wh_start <= c <= wh_end]
        co2_wh = self.co2[wh_cols].astype(float)
        rooms = co2_wh.index.get_level_values("room").unique()
        multi_room = len(rooms) > 1

        if multi_room:
            room_mean = co2_wh.groupby(level="room").mean().mean(axis=1)
            room_max  = co2_wh.groupby(level="room").max().max(axis=1)
            print("\n── Working-hours CO2 summary per room (mean over days) ──")
            for room in rooms:
                print(
                    f"  Room {room:2d}:  mean {room_mean[room]:6.1f} ppm   "
                    f"max {room_max[room]:6.1f} ppm"
                )
            print(f"\n  Overall mean : {co2_wh.values.mean():.1f} ppm")
            print(f"  Overall max  : {co2_wh.values.max():.1f} ppm")
        else:
            print("\n── Working-hours CO2 summary (all days) ──")
            print(f"  Mean : {co2_wh.values.mean():.1f} ppm")
            print(f"  Max  : {co2_wh.values.max():.1f} ppm")
            print(f"  Min  : {co2_wh.values.min():.1f} ppm")

        label = "Room-days" if multi_room else "Days"
        days_above = (co2_wh.max(axis=1) > CO2_SCORING_LIMIT).sum()
        print(f"  {label} above {CO2_SCORING_LIMIT:.0f} ppm: {days_above} / {len(co2_wh)}")

    def working_hours_arrays(
        self,
        room: int,
        day: int,
        wh_start: int = WH_START,
        wh_end: int = WH_END,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return working-hours CO2, ACH, and minute arrays for one room/day."""
        wh_cols = [c for c in self.co2.columns if wh_start <= c <= wh_end]
        co2_row = self.co2.loc[(room, day), wh_cols].astype(float).values
        ach_row = self.actions.loc[(room, day), wh_cols].astype(float).values
        minutes = np.array(wh_cols, dtype=int)
        return co2_row, ach_row, minutes

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _to_dict(self, value: float | int | dict) -> dict[int, float]:
        """Normalise scalar or dict input into a per-room dict."""
        if isinstance(value, dict):
            return value
        return {rid: value for rid in self._rooms}
