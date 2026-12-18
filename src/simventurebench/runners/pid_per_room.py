"""The per-room PID oracle, as a selection over the PID gain grid's configs -- no new simulation.

Rooms do not interact in this plant, so room *r*'s trajectory under gain *X* in
the PID gain grid is exactly what it would be if only room *r* used *X*. The oracle is
therefore a pick over data already held.

Selection rule: per room, the config with the lowest %time > limit, ties broken by
the lowest ACH.h. Reported three ways:

* in-sample over all 100 days (an optimistic upper bound) -> ``per_room_oracle.csv``;
* held out -- picked on days 0-49, scored on days 50-99, beside the single
  global SIMC gain on the same days -> ``per_room_oracle_split.csv``. The paper's
  PID-PerRoom until 2026-12-02, and still the picks run on the further day sets;
* **cross-fit** -- the same selection in both directions: picked on days 0-49 and scored
  on days 50-99 (the held-out pick), and picked on days 50-99 and scored on days 0-49
  -> ``per_room_oracle_crossfit.csv``. Every protocol day is scored with gains selected
  without it. The paper's PID-PerRoom since 2026-12-02; cite this one.

Run from the repo root, after ``src/simventurebench/runners/pid_grid.py`` and ``src/simventurebench/runners/pid_simc.py --run``::

    python -m simventurebench.runners.pid_per_room
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


from simventurebench.runners import pid_grid as tune_pid
from simventurebench.analysis.kpi import compute_kpis
from simventurebench.analysis.runs import load_run
from simventurebench.runners.pid_simc import RESULTS_DIR as SIMC_DIR, simc_grid_key

AXES = ["pct_time_above_limit", "vent_ach_h"]
SIMC = "simc"
TRAIN_DAYS = 50
CROSSFIT_PICKS = tune_pid.RESULTS_DIR / "per_room_oracle_crossfit.csv"
#: The two halves of the protocol days: (label, first day, end day exclusive).
HALVES = (("0-49", 0, TRAIN_DAYS), ("50-99", TRAIN_DAYS, tune_pid.N_DAYS))


def daily_axes() -> pd.DataFrame:
    """Per (run, room, day) values of both axes for every grid config and the SIMC point."""
    runs = {}
    for tau_i in tune_pid.TAU_I_MIN:
        for kp_magnitude in tune_pid.KP_MAGNITUDE:
            for kd_mode in tune_pid.TAU_D_MIN:
                run_dir = tune_pid.RESULTS_DIR / tune_pid.config_tag(tau_i, kp_magnitude, kd_mode)
                runs[(tau_i, kp_magnitude, kd_mode)] = load_run(str(run_dir), prefix="pid_",
                                                                rooms=tune_pid.EVAL_ROOMS)
    runs[SIMC] = load_run(str(SIMC_DIR / tune_pid.config_tag(*simc_grid_key())), prefix="pid_",
                          rooms=tune_pid.EVAL_ROOMS)
    _, daily = compute_kpis(runs, co2_limit=tune_pid.CO2_LIMIT)
    return daily[AXES].reset_index()


def pick_per_room(daily: pd.DataFrame) -> pd.DataFrame:
    """Each room's best grid config on the given days: lowest %>limit, then lowest air."""
    grid = daily[daily["run"] != SIMC]
    means = grid.groupby(["room", "run"])[AXES].mean().reset_index()
    return means.sort_values(["room"] + AXES).groupby("room").head(1)


def with_gain_columns(picks: pd.DataFrame) -> pd.DataFrame:
    """Split the (tau_i, |k_p|, kd_mode) run key into columns."""
    gains = pd.DataFrame(picks["run"].tolist(), columns=["tau_i_min", "kp_magnitude", "kd_mode"],
                         index=picks.index)
    return pd.concat([picks[["room"]], gains, picks.drop(columns=["room", "run"])], axis=1)


def scored_picks(pick_days: pd.DataFrame, score_days: pd.DataFrame) -> pd.DataFrame:
    """Each room's pick on ``pick_days``, with its means on ``score_days``."""
    rows = []
    for _, pick in pick_per_room(pick_days).iterrows():
        scored = score_days[(score_days["room"] == pick["room"])
                            & (score_days["run"].map(lambda run: run == pick["run"]))]
        tau_i, kp_magnitude, kd_mode = pick["run"]
        rows.append({"room": pick["room"], "tau_i_min": tau_i, "kp_magnitude": kp_magnitude,
                     "kd_mode": kd_mode, "train_pct": pick["pct_time_above_limit"],
                     "test_pct": scored["pct_time_above_limit"].mean(),
                     "test_ach": scored["vent_ach_h"].mean()})
    return pd.DataFrame(rows)


def crossfit(daily: pd.DataFrame) -> pd.DataFrame:
    """Two-fold cross-fit: each half of the days scored with the picks made on the other half."""
    halves = {label: daily[(daily["day"] >= first) & (daily["day"] < end)] for label, first, end in HALVES}
    (first_half, _, _), (second_half, _, _) = HALVES
    folds = pd.concat([scored_picks(halves[picked], halves[scored]).assign(picked_on=picked, scored_on=scored)
                       for picked, scored in ((first_half, second_half), (second_half, first_half))],
                      ignore_index=True)
    return folds[["picked_on", "scored_on", *[c for c in folds.columns if c not in ("picked_on", "scored_on")]]]


def main() -> None:
    """Write the three oracle tables and print the held-out and cross-fit comparisons."""
    daily = daily_axes()

    in_sample = with_gain_columns(pick_per_room(daily)).rename(
        columns={"pct_time_above_limit": "pct", "vent_ach_h": "ach"})
    in_sample.to_csv(tune_pid.RESULTS_DIR / "per_room_oracle.csv", index=False)

    train, test = daily[daily["day"] < TRAIN_DAYS], daily[daily["day"] >= TRAIN_DAYS]
    split = scored_picks(train, test)
    split.to_csv(tune_pid.RESULTS_DIR / "per_room_oracle_split.csv", index=False)
    folds = crossfit(daily)
    folds.to_csv(CROSSFIT_PICKS, index=False)

    simc_test, simc_all = test[test["run"] == SIMC], daily[daily["run"] == SIMC]
    limit = f"%>{tune_pid.CO2_LIMIT:.0f}"
    print(in_sample.to_string(index=False), "\n")
    print(split.to_string(index=False), "\n")
    print(folds.to_string(index=False), "\n")
    print(f"held out, mean over eval rooms: oracle {limit} {split['test_pct'].mean():.4f}  "
          f"ACH.h {split['test_ach'].mean():.3f}")
    print(f"                   global SIMC gain {limit} {simc_test['pct_time_above_limit'].mean():.4f}  "
          f"ACH.h {simc_test['vent_ach_h'].mean():.3f}")
    print(f"cross-fit, all {tune_pid.N_DAYS} days: oracle {limit} {folds['test_pct'].mean():.4f}  "
          f"ACH.h {folds['test_ach'].mean():.3f}")
    print(f"                   global SIMC gain {limit} {simc_all['pct_time_above_limit'].mean():.4f}  "
          f"ACH.h {simc_all['vent_ach_h'].mean():.3f}")


if __name__ == "__main__":
    main()
