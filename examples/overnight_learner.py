"""A controller that learns overnight: it moves its own threshold after each day.

Each room's controller ventilates fully above its threshold and at a low rate below it.
After a day with any time above the limit it lowers the threshold; after a day without,
it raises it again, up to the operating target. ``end_of_day`` receives the day's
readings, rates and KPIs (a ``svb.DayRecord``): the placement of LLM-Tuner and LLM-Rules.

    python examples/overnight_learner.py              # the 100 protocol days, about 25 s
    python examples/overnight_learner.py --days 5     # a quick check

Needs only the core install; nothing is written to disk.
"""
from __future__ import annotations

import argparse

import simventurebench as svb

FULL_ACH = 4.0
LOW_ACH = 0.5  # one of the actuator's levels, 0.25 ACH apart
STEP_PPM = 25.0
SHOWN = ["pct_time_above_limit", "air_vol_m3", "energy_kwh", "gap_vs_pid_derived", "p_holm"]


class NightlyThreshold:
    """On/off around a threshold that each night's result moves."""

    def __init__(self, room: svb.RoomInfo) -> None:
        self.target = room.target_ppm
        self.threshold = room.target_ppm

    def act(self, obs: svb.Observation) -> float:
        """The mechanical ventilation rate [ACH] for the next 10 minutes."""
        return FULL_ACH if obs.co2_ppm > self.threshold else LOW_ACH

    def end_of_day(self, day: svb.DayRecord) -> None:
        """After the day's last step: lower the threshold after a day above the limit."""
        if day.kpis["pct_time_above_limit"] > 0:
            self.threshold -= STEP_PPM
        else:
            self.threshold = min(self.threshold + STEP_PPM, self.target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--days", type=int, default=100, help="protocol days to run (default 100)")
    args = parser.parse_args()

    learners: dict[int, NightlyThreshold] = {}

    def build(room: svb.RoomInfo) -> NightlyThreshold:  # keeps each room's learner to read it afterwards
        learners[room.room] = NightlyThreshold(room)
        return learners[room.room]

    result = svb.run(build, svb.Scenario(days=args.days))
    print(svb.compare(result)[SHOWN].round(3).to_string())
    print("\nThreshold after the last night [ppm]:",
          ", ".join(f"room {room} {learner.threshold:g}" for room, learner in learners.items()))


if __name__ == "__main__":
    main()
