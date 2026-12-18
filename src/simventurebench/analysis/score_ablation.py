"""Score the ablation of the nightly reflection (Methods 2.6, Fig. 6, Table S4).

Writes ``results/reflection_test/daily_kpis.csv``: one row per run, room and day, the run
named ``<model>|<cell>|<day offset>``. Each 10-day window is scored against its own
slice of the 100-day Occupancy-aware reference.

Run from the repository root::

    python -m simventurebench.analysis.score_ablation
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from simventurebench.analysis.kpi import compute_kpis
from simventurebench.analysis.runs import load_run
from simventurebench.arms import REPORTED_CELLS
from simventurebench import paths
from simventurebench.protocol.config import ROOMS
from simventurebench.runners.ablation import DAY_OFFSETS, N_DAYS, RESULTS_ROOT, run_dir

LOG = logging.getLogger("score_ablation")

#: The two models of the ablation, in the order of the table.
MODELS: tuple[str, ...] = ("ministral-8b", "qwen3.5-9b")
DEFAULT_OUT = RESULTS_ROOT / "daily_kpis.csv"
CLAIRVOYANT = paths.RESULTS / "occupancy_aware"
RUN_PREFIX = "llm_lessons_"


def window_slice(frame: pd.DataFrame, day_offset: int) -> pd.DataFrame:
    """The reference's days for one seed window, renumbered to the run's 0..n-1."""
    days = range(day_offset, day_offset + N_DAYS)
    sliced = frame[frame.index.get_level_values("day").isin(days)].copy()
    sliced.index = pd.MultiIndex.from_arrays(
        [sliced.index.get_level_values("room"),
         sliced.index.get_level_values("day") - day_offset],
        names=["room", "day"])
    return sliced


def score() -> pd.DataFrame:
    """Per-room-day KPIs of every model, reported variant and window, in that order.

    Returns:
        One row per run, room and protocol day; the ``run`` column names model, cell
        and window.
    """
    ideal = load_run(str(CLAIRVOYANT), prefix="occupancy_aware_", rooms=ROOMS)[0]
    frames = []
    for model in MODELS:
        for cell in REPORTED_CELLS:
            for day_offset in DAY_OFFSETS:
                directory = run_dir(model, cell, day_offset)
                if not (directory / f"{RUN_PREFIX}co2.csv").exists():
                    sys.exit(f"missing run: {directory}")
                runs = {f"{model}|{cell}|{day_offset}": load_run(str(directory), prefix=RUN_PREFIX, rooms=ROOMS)}
                _, daily = compute_kpis(runs, ideal_co2=window_slice(ideal, day_offset))
                daily = daily.reset_index()
                daily["day"] += day_offset  # protocol days, so windows stay paired with the 100-day arms
                frames.append(daily)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="CSV of per-room-day KPIs")
    args = parser.parse_args()
    daily = score()
    daily.to_csv(args.out, index=False)
    LOG.info("wrote %d room-days of %d runs to %s", len(daily), daily.run.nunique(), Path(args.out))


if __name__ == "__main__":
    main()
