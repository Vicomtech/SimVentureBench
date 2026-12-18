"""Score your own controller beside the paper's baselines, on the same simulated days.

The controller here is an on/off law: full ventilation above the operating target, none
once the CO2 reading has fallen 100 ppm below it. Replace ``OnOff`` with your own: it needs
an ``act`` method, and may have ``reset`` and ``end_of_day`` (see simventurebench.interface).

    python examples/evaluate_controller.py              # the 100 protocol days, about 30 s
    python examples/evaluate_controller.py --days 2     # a quick check

Needs only the core install; nothing is written to disk.
"""
from __future__ import annotations

import argparse

import simventurebench as svb

HYSTERESIS_PPM = 100.0
FULL_ACH = 4.0  # the actuator's range is 0-4 ACH of mechanical ventilation
SHOWN = ["pct_time_above_limit", "air_vol_m3", "energy_kwh", "pct_at_target", "gap_vs_pid_derived", "p_holm"]


class OnOff:
    """Full ventilation above the target, none once CO2 is HYSTERESIS_PPM below it."""

    def __init__(self, room: svb.RoomInfo) -> None:
        self.on = False

    def reset(self) -> None:
        """Each morning, before the first step."""
        self.on = False

    def act(self, obs: svb.Observation) -> float:
        """The mechanical ventilation rate [ACH] for the next 10 minutes."""
        if obs.co2_ppm > obs.target_ppm:
            self.on = True
        elif obs.co2_ppm < obs.target_ppm - HYSTERESIS_PPM:
            self.on = False
        return FULL_ACH if self.on else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--days", type=int, default=100, help="protocol days to run (default 100)")
    args = parser.parse_args()
    result = svb.run(OnOff, svb.Scenario(days=args.days))
    print(svb.compare(result, ["Linear-DCV"])[SHOWN].round(3).to_string())


if __name__ == "__main__":
    main()
