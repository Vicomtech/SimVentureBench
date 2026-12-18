"""Scores the three no-LLM controls against the rules fixed before they ran.

Those rules state for each control what is
reported and how it is read: PID-Derived at the target that moves LLM-Tuner's
air, the tuner prompt's rules as code, and LLM-Rules' default table without
revisions on the further day sets. Section 4 is descriptive and was added after
the results of section 2: how LLM-Tuner's own decisions relate to the rules in
its prompt. Section 5 (for the energy subsection of the paper) derives
the energy of the overnight arms and of PID at both targets on the five day sets
from the stored runs, with the split of :mod:`simventurebench.analysis.energy`.
Section 6 scores, on the scored rooms, the setting of the gain grid that dominates
PID-Derived in the check of ``pid_derived_gains/derived.json`` (a row of the paper's Table 4).

Run from the repo root::

    python -m simventurebench.analysis.controls
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd


from simventurebench.analysis.energy import split_room  # noqa: E402
from simventurebench.analysis.day_sets import DAY_SETS, NOISE_LEVELS, RESULTS  # noqa: E402
from simventurebench.llm.pid_tuner import (  # noqa: E402
    _SEED_KP_MAGNITUDE,
    _SEED_TAU_I_MIN,
    RULE_EASE_BELOW_PPM,
    RULE_STREAK,
    RULE_VARIANTS,
)
from simventurebench.analysis.supplement import (  # noqa: E402
    AIR, MEETING_ROOMS, PCT, STEP_MIN, VOLUMES, WORK_END, WORK_START, bootstrap_interval, paired_p, score,
)
from simventurebench.protocol.ventilation import CO2_OPERATING_TARGET, CO2_SCORING_LIMIT  # noqa: E402

LOG = logging.getLogger("review_controls")
SWEEP_TARGETS = range(1005, 1051, 5)
ISO_AIR_TARGET = 1025  # [ppm] the sweep target closest to the tuner's air on v1-100d (section 1 checks it)
TUNER, TUNER_PREFIX = "llm_tuner", "llm_tuner"
MOVE = 0.01  # a relative change of a gain below this counts as "unchanged"
ENERGY, ENERGY_CUBE, FAN, FAN_CONST = "energy_kwh", "energy_cube_kwh", "fan_kwh", "fan_const_kwh"
#: The arms of the paper's table of the overnight arms: label -> (run directory, file prefix).
OVERNIGHT_ARMS = {"tuner": (TUNER, TUNER_PREFIX), "pid_shifted": (f"pid_derived_target{ISO_AIR_TARGET}", "pid_derived"),
                  "rules": ("llm_rules", "llm_rules")}


def pid_at(target: int, suffix: str = "") -> pd.DataFrame:
    """PID-Derived at a target on a day set; the common target has no target suffix."""
    tag = "" if target == CO2_OPERATING_TARGET else f"_target{target}"
    return score(RESULTS / f"pid_derived{tag}{suffix}", "pid_derived")


def daily(run: pd.DataFrame, base: pd.DataFrame, column: str, rooms: list[int] | None = None) -> pd.Series:
    """Paired difference run minus base, averaged over the rooms of each day."""
    diff = run[column] - base.loc[run.index][column]
    return (diff if rooms is None else diff.loc[rooms]).groupby("day").mean()


def comparison(run: pd.DataFrame, base: pd.DataFrame) -> dict[str, float]:
    """Levels of both runs and the paired day-level differences run minus base on both axes."""
    pct, air = daily(run, base, PCT), daily(run, base, AIR)
    low, high = bootstrap_interval(air)
    return {"run_pct": run[PCT].mean(), "base_pct": base[PCT].mean(), "d_pct": pct.mean(), "p_pct": paired_p(pct),
            "d_pct_meeting": daily(run, base, PCT, MEETING_ROOMS).mean(),
            "p_meeting": paired_p(daily(run, base, PCT, MEETING_ROOMS)),
            "run_air": run[AIR].mean(), "base_air": base[AIR].mean(), "d_air": air.mean(),
            "air_lo": low, "air_hi": high, "p_air": paired_p(air)}


def over_sets(run_dir: str, run_prefix: str, base_of: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One comparison per day set and one pooled over all days of the five sets."""
    rows, runs, bases = [], [], []
    for name, suffix in DAY_SETS.items():
        run, base = score(RESULTS / f"{run_dir}{suffix}", run_prefix), base_of[name]
        rows.append({"days": name, **comparison(run, base)})
        runs.append(pd.concat({name: run}, names=["set"]))
        bases.append(pd.concat({name: base}, names=["set"]))
    run, base = pd.concat(runs), pd.concat(bases)
    pooled = {column: (run[column] - base[column]) for column in (PCT, AIR)}
    by_day = {column: diff.groupby(["set", "day"]).mean() for column, diff in pooled.items()}
    meeting = pooled[PCT][pooled[PCT].index.get_level_values("room").isin(MEETING_ROOMS)].groupby(["set", "day"]).mean()
    low, high = bootstrap_interval(by_day[AIR])
    rows.append({"days": "pooled", "run_pct": run[PCT].mean(), "base_pct": base[PCT].mean(),
                 "d_pct": by_day[PCT].mean(), "p_pct": paired_p(by_day[PCT]), "d_pct_meeting": meeting.mean(),
                 "p_meeting": paired_p(meeting), "run_air": run[AIR].mean(), "base_air": base[AIR].mean(),
                 "d_air": by_day[AIR].mean(), "air_lo": low, "air_hi": high, "p_air": paired_p(by_day[AIR])})
    return pd.DataFrame(rows).set_index("days")


def iso_air_pid() -> None:
    LOG.info("\n=== 1. PID-Derived at the target that moves LLM-Tuner's air ===")
    tuner_air = score(RESULTS / TUNER, TUNER_PREFIX)[AIR].mean()
    sweep = pd.DataFrame([{"target": t, "pct": pid_at(t)[PCT].mean(), "air": pid_at(t)[AIR].mean()}
                          for t in (int(CO2_OPERATING_TARGET), *SWEEP_TARGETS)]).set_index("target")
    sweep["air_minus_tuner"] = sweep["air"] - tuner_air
    star = int(sweep.loc[list(SWEEP_TARGETS), "air_minus_tuner"].abs().idxmin())
    LOG.info("v1-100d, LLM-Tuner air %.1f m3:\n%s\niso-air target T* = %d ppm", tuner_air,
             sweep.round(3).to_string(), star)
    if star != ISO_AIR_TARGET:
        raise ValueError(f"the sweep selects {star} ppm, the further day sets were run at {ISO_AIR_TARGET} ppm")
    LOG.info("\nLLM-Tuner (run) against PID at T* (base), paired by day:\n%s",
             over_sets(TUNER, TUNER_PREFIX, {n: pid_at(star, s) for n, s in DAY_SETS.items()}).round(4).to_string())
    common = {n: pid_at(int(CO2_OPERATING_TARGET), s) for n, s in DAY_SETS.items()}
    LOG.info("\nLLM-Tuner (run) against PID at the common target (base):\n%s",
             over_sets(TUNER, TUNER_PREFIX, common).round(4).to_string())
    meta = {n: score(RESULTS / f"llm_rules{s}", "llm_rules") for n, s in DAY_SETS.items()}
    LOG.info("LLM-Rules, time above the limit by room [%%]: %s",
             {n: m.groupby("room")[PCT].mean().round(3).to_dict() for n, m in meta.items()})
    LOG.info("\nPID at T* (run) against PID at the common target (base):\n%s",
             over_sets(f"pid_derived_target{star}", "pid_derived", common).round(4).to_string())


def final_gains(directory: Path) -> str:
    """|Kp| and tau_i of each room after the last night of a tuner run."""
    history = pd.read_csv(directory / "param_history.csv")
    last = history[history["day"] == history["day"].max()]
    return "  ".join(f"{int(r.room)}: {r.kp_magnitude:.4f}/{r.tau_i_min:.0f}" for r in last.itertuples())


def rule_tuner() -> None:
    LOG.info("\n=== 2. The tuner prompt's rules as code (no LLM) ===")
    llm = {n: score(RESULTS / f"{TUNER}{s}", TUNER_PREFIX) for n, s in DAY_SETS.items()}
    pid = {n: pid_at(int(CO2_OPERATING_TARGET), s) for n, s in DAY_SETS.items()}
    for variant in RULE_VARIANTS:
        name = f"llm_tuner_rules_as_code_{variant}"
        LOG.info("\n%s (run) against LLM-Tuner (base):\n%s", variant,
                 over_sets(name, TUNER_PREFIX, llm).round(4).to_string())
        LOG.info("%s (run) against PID-Derived (base), pooled: %s", variant,
                 over_sets(name, TUNER_PREFIX, pid).loc["pooled"].round(4).to_dict())
        LOG.info("final gains by room (|Kp|/tau_i): v1 %s", final_gains(RESULTS / name))
    LOG.info("LLM-Tuner final gains: v1 %s", final_gains(RESULTS / TUNER))
    rows = []
    for sigma in NOISE_LEVELS:
        row = {"sigma": sigma, "pid_pct": score(RESULTS / f"pid_derived_noise{sigma}", "pid_derived")[PCT].mean()}
        runs = {"llm": f"{TUNER}_noise{sigma}", **{v: f"llm_tuner_rules_as_code_{v}_noise{sigma}" for v in RULE_VARIANTS}}
        for label, name in runs.items():
            run = score(RESULTS / name, TUNER_PREFIX)
            row[f"{label}_pct"], row[f"{label}_air"] = run[PCT].mean(), run[AIR].mean()
        row["rules_gains"] = final_gains(RESULTS / f"llm_tuner_rules_as_code_ease-first_noise{sigma}")
        rows.append(row)
    LOG.info("\nUnder sensor noise (v1-100d), time above the limit [%%] and outdoor air [m3]:\n%s",
             pd.DataFrame(rows).set_index("sigma").round(2).to_string())


def situation(max_co2: float, earlier: list[float]) -> str:
    """The case of the prompt's rules that a day falls under, as RuleProposer reads them."""
    if max_co2 >= CO2_SCORING_LIMIT:
        streak = len(earlier) == RULE_STREAK and all(m >= CO2_SCORING_LIMIT for m in earlier)
        return "breach, third in a row" if streak else "breach"
    return "well below target" if max_co2 < RULE_EASE_BELOW_PPM else "between: rules say hold"


def move(new: float, old: float) -> str:
    change = new / old - 1
    return "raise" if change > MOVE else "lower" if change < -MOVE else "same"


def tuner_decisions() -> None:
    LOG.info("\n=== 4. Descriptive, added after section 2: LLM-Tuner's decisions against its rules ===")
    rows = []
    for name, suffix in DAY_SETS.items():
        history = pd.read_csv(RESULTS / f"{TUNER}{suffix}" / "param_history.csv")
        for _, room in history.groupby("room"):
            room = room.sort_values("day").reset_index(drop=True)
            for i, row in room[room["llm_called"]].iterrows():
                before = room.iloc[i - 1] if i else pd.Series({"kp_magnitude": _SEED_KP_MAGNITUDE,
                                                                 "tau_i_min": _SEED_TAU_I_MIN})
                earlier = list(room["max_co2_ppm"].iloc[max(0, i - RULE_STREAK):i][::-1])
                rows.append({"set": name, "situation": situation(row["max_co2_ppm"], earlier),
                             "kp": move(row["kp_magnitude"], before["kp_magnitude"]),
                             "tau_i": move(row["tau_i_min"], before["tau_i_min"])})
    calls = pd.DataFrame(rows)
    LOG.info("calls per set: %s", calls.groupby("set").size().to_dict())
    LOG.info("|Kp| decision by situation, five sets pooled:\n%s",
             pd.crosstab(calls["situation"], calls["kp"], margins=True).to_string())
    LOG.info("tau_i decision by situation:\n%s", pd.crosstab(calls["situation"], calls["tau_i"], margins=True).to_string())


def scored_with_energy(directory: Path, prefix: str) -> pd.DataFrame:
    """A run's scores per room and day with its derived energy [kWh] added.

    Energy is Li and Cai's Eq. 19 as in :mod:`simventurebench.analysis.energy`: the total
    under the square fan law of the paper, the total under a cubic law, the fan term,
    and the fan term of the same air delivered at a constant rate.
    """
    actions = pd.read_csv(directory / f"{prefix}_actions.csv").set_index(["room", "day"])
    actions.columns = [int(float(c)) for c in actions.columns]
    working = [c for c in actions.columns if WORK_START <= c <= WORK_END]
    frames = []
    for room in VOLUMES:
        block = actions.xs(room, level="room")[working]
        parts = split_room(block.to_numpy(float), room, STEP_MIN / 60)
        frames.append(pd.DataFrame({
            "room": room, "day": block.index, ENERGY: parts["thermal_kwh"] + parts["fan_kwh"],
            ENERGY_CUBE: parts["thermal_kwh"] + parts["fan_cube_kwh"], FAN: parts["fan_kwh"],
            FAN_CONST: parts["fan_const_kwh"]}))
    return score(directory, prefix).join(pd.concat(frames).set_index(["room", "day"]))


def overnight_runs() -> dict[str, pd.DataFrame]:
    """PID at the common target and the three arms of ``OVERNIGHT_ARMS`` on all five day sets, stacked by set."""
    arms = {"pid": ("pid_derived", "pid_derived"), **OVERNIGHT_ARMS}
    return {arm: pd.concat({name: scored_with_energy(RESULTS / f"{directory}{suffix}", prefix)
                            for name, suffix in DAY_SETS.items()}, names=["set"])
            for arm, (directory, prefix) in arms.items()}


def overnight_summary(runs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per day set and pooled: PID's time above the limit, and each arm's level, air and energy against PID."""
    rows = []
    for name in [*DAY_SETS, "pooled"]:
        pick = (lambda frame: frame) if name == "pooled" else (lambda frame: frame.xs(name, level="set"))
        base = pick(runs["pid"])
        row = {"days": name, "pid_pct": base[PCT].mean()}
        for arm in OVERNIGHT_ARMS:
            run = pick(runs[arm])
            row |= {f"{arm}_pct": run[PCT].mean(), f"{arm}_air": 100 * (run[AIR].mean() / base[AIR].mean() - 1),
                    f"{arm}_energy": 100 * (run[ENERGY].mean() / base[ENERGY].mean() - 1)}
        rows.append(row)
    return pd.DataFrame(rows).set_index("days")


def energy_on_sets() -> None:
    LOG.info("\n=== 5. Derived energy of the overnight arms and PID at both targets, five day sets ===")
    runs = overnight_runs()
    LOG.info("per set and pooled [%% above the limit; air and energy in %% against PID at the common target]:\n%s",
             overnight_summary(runs).round(3).to_string())
    by_day = lambda frame, column: frame[column].groupby(["set", "day"]).mean()
    for arm, base in (("tuner", "pid"), ("pid_shifted", "pid"), ("rules", "pid"), ("tuner", "pid_shifted")):
        line = [f"{arm} minus {base}, pooled:"]
        for column in (ENERGY, ENERGY_CUBE):
            diff = by_day(runs[arm], column) - by_day(runs[base], column)
            low, high = bootstrap_interval(diff)
            line.append(f"{column} {diff.mean():+.3f} kWh [{low:+.3f}, {high:+.3f}] "
                        f"({100 * diff.mean() / runs[base][column].mean():+.1f} %), p = {paired_p(diff):.2g};")
        LOG.info(" ".join(line))
    LOG.info("fan energy above the same air at a constant rate [%%], pooled: %s",
             {arm: round(100 * (frame[FAN].sum() / frame[FAN_CONST].sum() - 1)) for arm, frame in runs.items()})
    daily = pd.read_csv(RESULTS / "main_table_daily.csv")
    oracle = daily[daily.run == "pid_per_room"].groupby("day")[ENERGY].mean()
    for arm in ("pid_derived", "llm_tuner", "llm_rules", "mpc_forecast"):
        other = daily[daily.run == arm].groupby("day")[ENERGY].mean()
        LOG.info("protocol days (PID-PerRoom by cross-fit): PID-PerRoom %.2f kWh against %s %.2f kWh, %+.1f %%, "
                 "p = %.2g", oracle.mean(), arm, other.mean(), 100 * (oracle.mean() / other.mean() - 1),
                 paired_p(oracle - other))


def grid_check() -> None:
    LOG.info("\n=== 6. The setting of the gain grid that dominates PID-Derived, protocol days ===")
    from simventurebench.runners.pid_grid import config_tag
    validation = json.loads((RESULTS / "pid_derived_gains" / "derived.json").read_text())["validation"]
    pid = pid_at(int(CO2_OPERATING_TARGET))
    for config in validation["dominator_configs"]:
        tag = config_tag(config["tau_i_min"], config["kp_magnitude"], config["kd_mode"])
        run = score(RESULTS / "pid_gain_grid" / tag, "pid")
        run = run[run.index.get_level_values("room").isin(list(VOLUMES))]  # the grid ran all 14 rooms
        LOG.info("%s: %.3f %% above the limit on %.1f m3 of air; PID-Derived %.3f %% on %.1f m3 (%+.1f %% air)",
                 tag, run[PCT].mean(), run[AIR].mean(), pid[PCT].mean(), pid[AIR].mean(),
                 100 * (run[AIR].mean() / pid[AIR].mean() - 1))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    np.seterr(all="ignore")
    iso_air_pid()
    rule_tuner()
    tuner_decisions()
    energy_on_sets()
    grid_check()


if __name__ == "__main__":
    main()
