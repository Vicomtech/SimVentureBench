"""Tune a baseline's setting on one set of days, then score the pick on another.

PID-Derived's integral time is tried at three values under a noisy sensor on day set v2,
and the value with the least time above the limit (ties: the least outdoor air) is scored
on the protocol's days, beside PID-Derived under the same noisy sensor. Picking and scoring
on the same days would flatter the pick.

    python examples/tune_pid.py              # 100 days per run, about 45 s
    python examples/tune_pid.py --days 5     # a quick check

Needs only the core install; nothing is written to disk.
"""
from __future__ import annotations

import argparse

import pandas as pd

import simventurebench as svb
from simventurebench.baselines import PIDDerived

TAU_I_MIN = (20.0, 40.0, 80.0)  # integral times to try [min]; 40 is PID-Derived's
SENSOR_NOISE_PPM = 75.0
TUNING_DAY_SET = "v2"
PICK_BY = ["pct_time_above_limit", "air_vol_m3"]
SHOWN = ["pct_time_above_limit", "air_vol_m3", "energy_kwh", "gap_vs_pid_derived", "p_holm"]


def pid(tau_i: float):
    """A factory for svb.run: PID-Derived with its integral time set."""
    return lambda room: PIDDerived(room, tau_i=tau_i)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--days", type=int, default=100, help="days per run (default 100)")
    args = parser.parse_args()

    tuning = svb.Scenario(days=args.days, day_set=TUNING_DAY_SET, sensor_noise_ppm=SENSOR_NOISE_PPM)
    tried = pd.DataFrame({tau_i: svb.run(pid(tau_i), tuning).kpis()[PICK_BY].mean() for tau_i in TAU_I_MIN}).T
    tried.index.name = "tau_i_min"
    best = tried.sort_values(PICK_BY).index[0]
    print(f"Tuning on day set {TUNING_DAY_SET}, means over rooms:\n{tried.round(3).to_string()}\n")

    scoring = svb.Scenario(days=args.days, sensor_noise_ppm=SENSOR_NOISE_PPM)
    picked = svb.run(pid(best), scoring, name=f"pid_tau_i_{best:g}")
    print(f"Scored on the protocol's days:\n{svb.compare(picked)[SHOWN].round(3).to_string()}")


if __name__ == "__main__":
    main()
