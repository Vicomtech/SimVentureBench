"""Generate per-room occupancy profiles from the shared multi-room simulation.

Runs a single BuildingSimulator with all 14 rooms and 60 shared agents for
N_DAYS days (default 500) with no mechanical ventilation.  Records the
per-room people count at every minute and writes the result to occupancy.csv
in the format expected by :func:`mpc_controller.load_occupancy_profiles`.

Ventilation does not affect agent movement — only CO2 — so the resulting
occupancy profiles are valid feedforward forecasts for any controller.

Output format (same as existing occupancy.csv)::

    room, day, 0, 1, 2, …, 1439

Run from the repo root:
    python -m simventurebench.sim.generate_occupancy
"""
from simventurebench import paths
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm


from simventurebench.protocol.building import ROOM_DESIGN
from simventurebench.sim.simulator import BuildingSimulator

ROOMS = list(ROOM_DESIGN)
N_DAYS = 500
MINUTES_PER_DAY = 1440
OUTPUT_PATH = paths.OCCUPANCY_CSV


def generate():
    t0 = time.perf_counter()

    sim = BuildingSimulator(rooms=ROOMS, timestep=1)
    sim.reset()

    # Pre-allocate: [n_days, n_rooms, 1440]
    n_rooms = len(ROOMS)
    room_idx = {r: i for i, r in enumerate(ROOMS)}
    data = np.zeros((N_DAYS, n_rooms, MINUTES_PER_DAY), dtype=np.int16)

    for day in tqdm(range(N_DAYS), desc="Generating occupancy profiles", unit="day"):
        for minute in range(MINUTES_PER_DAY):
            sim.step({r: 0.0 for r in ROOMS})
            for r in ROOMS:
                data[day, room_idx[r], minute] = sim.people[r]
        sim.next_day()

    elapsed = time.perf_counter() - t0
    print(f"Simulation done in {elapsed:.1f}s ({elapsed / N_DAYS:.2f}s/day)")

    # Write CSV
    col_names = ["room", "day"] + [str(m) for m in range(MINUTES_PER_DAY)]
    lines = [",".join(col_names)]
    for day in range(N_DAYS):
        for r in ROOMS:
            row = [str(r), str(day)] + [
                str(data[day, room_idx[r], m]) for m in range(MINUTES_PER_DAY)
            ]
            lines.append(",".join(row))

    OUTPUT_PATH.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUTPUT_PATH}  ({N_DAYS} days × {n_rooms} rooms)")

    # Quick summary
    for r in ROOMS:
        room_data = data[:, room_idx[r], :]
        peak_median = np.median(room_data, axis=0).max()
        peak_mean = room_data.mean(axis=0).max()
        peak_max = room_data.max()
        print(
            f"  Room {r:2d}: peak_median={peak_median:5.1f}  "
            f"peak_mean={peak_mean:5.1f}  peak_max={peak_max:3d}"
        )


if __name__ == "__main__":
    generate()
