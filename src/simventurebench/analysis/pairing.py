"""Check that saved LLM runs saw the seeded occupancy -- the premise of every paired test.

Each run's people matrix must equal the seed list's, taken from the 100-day
clairvoyant run over the same days (a run in ``..._d<offset>`` covers days
offset..offset+n-1). A retried LLM call used to shift the day's occupancy while
reporting success (``simventurebench.protocol.seeds.isolate_global_rng``); this is the after-the-fact
check, and the audit of 2026-09-24 that found only cold-started probes affected.

Runs on forced stress profiles are skipped: they replace the occupancy by
design and are paired with each other, not with the seed list.

Run from the repo root::

    python -m simventurebench.analysis.pairing [RUN_DIR ...]   # default: every LLM run
"""
from __future__ import annotations

from simventurebench import paths
import argparse
import re
import sys
from pathlib import Path

import pandas as pd


from simventurebench.analysis.runs import load_run
from simventurebench.protocol.seeds import SEED_LIST_ID, SEED_LIST_SUFFIX

RESULTS = paths.RESULTS
#: The reference run on the active seed list (see simventurebench.protocol.seeds.SEED_LIST_SUFFIX).
REFERENCE = RESULTS / f"occupancy_aware{SEED_LIST_SUFFIX}"
from simventurebench.protocol.config import ROOMS
SKIP = ("stress_profiles",)


def reference_window(reference: pd.DataFrame, offset: int, days: int) -> pd.DataFrame:
    """The seed list's occupancy for one window, renumbered to the run's days 0..n-1."""
    window = reference[reference.index.get_level_values("day").isin(range(offset, offset + days))].copy()
    window.index = pd.MultiIndex.from_arrays(
        [window.index.get_level_values("room"), window.index.get_level_values("day") - offset],
        names=["room", "day"])
    return window.sort_index()


def load_reference() -> pd.DataFrame:
    """The seed list's occupancy, as the 100-day clairvoyant run saw it."""
    return load_run(str(REFERENCE), prefix="occupancy_aware_", rooms=ROOMS)[2].sort_index()


def compare(frame: pd.DataFrame, reference: pd.DataFrame, offset: int) -> list[int] | None:
    """Days whose occupancy differs from the seed list; None if the run is not checkable."""
    if set(frame.index.get_level_values("room")) != set(ROOMS):
        return None
    days = frame.index.get_level_values("day").nunique()
    if offset + days > reference.index.get_level_values("day").nunique():
        return None
    expected = reference_window(reference, offset, days)
    return [d for d in range(days) if not frame.xs(d, level="day").equals(expected.xs(d, level="day"))]


def unpaired_days(run_dir: Path, reference: pd.DataFrame) -> list[int] | None:
    """:func:`compare` for a saved run, inferring its offset from a ``_d<offset>`` name."""
    people = next(run_dir.glob("llm_*_people.csv"), None)
    if people is None:
        return None
    prefix = people.name[: -len("people.csv")]
    frame = load_run(str(run_dir), prefix=prefix, rooms=ROOMS)[2].sort_index()
    offset = int(m.group(1)) if (m := re.search(r"_d(\d+)$", run_dir.name)) else 0
    return compare(frame, reference, offset)


def assert_paired(run_dir: str | Path, prefix: str, day_offset: int = 0) -> None:
    """Stop the calling runner unless its run saw the seeded occupancy on every day.

    Called at the end of every LLM runner, after its outputs are saved, so a failed
    run stays inspectable. Exits non-zero, which also halts the ablation and lesson-sweep drivers
    (they run the runner with ``check=True``).

    Args:
        run_dir: The run's output directory.
        prefix: The runner's file prefix, e.g. ``"llm_lessons_"``.
        day_offset: Seed-list entry of the run's day 0.
    """
    if not (REFERENCE / "occupancy_aware_people.csv").exists():
        print(f"[pairing] reference {REFERENCE} missing -- occupancy NOT verified", flush=True)
        return
    frame = load_run(str(run_dir), prefix=prefix, rooms=ROOMS)[2].sort_index()
    unpaired = compare(frame, load_reference(), day_offset)
    if unpaired is None:
        print(f"[pairing] {run_dir}: not checkable against the 4-room seed list -- NOT verified", flush=True)
    elif unpaired:
        sys.exit(f"[pairing] UNPAIRED: {run_dir} days {unpaired} differ from seed list '{SEED_LIST_ID}' "
                 f"(offset {day_offset}). Outputs kept for inspection; do not use this run.")
    else:
        days = frame.index.get_level_values("day").nunique()
        print(f"[pairing] occupancy matches seed list '{SEED_LIST_ID}' on all {days} days "
              f"(offset {day_offset})", flush=True)


def main() -> None:
    """Check the given run directories, or every saved LLM run."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="*", help="run directories (default: every LLM run under results)")
    args = parser.parse_args()
    runs = ([Path(r) for r in args.runs] if args.runs else
            sorted({p.parent for p in RESULTS.glob("**/llm_*_people.csv")
                    if not any(part in SKIP for part in p.parts)}))
    reference = load_reference()
    checked, bad = 0, 0
    for run in runs:
        days = unpaired_days(run, reference)
        if days is None:
            continue
        checked += 1
        if days:
            bad += 1
            print(f"UNPAIRED  {run.relative_to(paths.RESULTS)}: days {days[:10]}{' ...' if len(days) > 10 else ''}")
    print(f"{checked} runs checked, {bad} unpaired")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
