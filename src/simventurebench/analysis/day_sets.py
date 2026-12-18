"""Score the runs on the further day sets and the extra controls against the comparisons fixed beforehand.

Section 8 is the paper's day-set table: every arm on the five day sets it ran,
with one pooled test per arm as the test of record. The earlier sections, each printed
as a table: the arms on the fresh day list ``v2-100d`` beside the same arms on
``v1-100d``; the three runs of LLM-Rules; PID-Derived with LLM-Rules' override; the
tuner with random proposals; the RL policy with the highest training reward. Runs that
do not exist yet are skipped with a note, so the script can be run while a queue is
still going.

Run from the repo root::

    python -m simventurebench.analysis.day_sets
"""
from __future__ import annotations

from simventurebench import paths
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd


from simventurebench.analysis.supplement import (  # noqa: E402
    AIR, MEETING_ROOMS, PCT, VOLUMES, bootstrap_interval, holm, paired_p, pooled, score,
)
from simventurebench.arms import ARMS as REGISTRY, MAIN_TEXT_ORDER as REGISTRY_ORDER  # noqa: E402
from simventurebench.protocol.ventilation import CO2_SCORING_LIMIT  # noqa: E402

LOG = logging.getLogger("parked")
RESULTS = paths.RESULTS
RL_SEEDS = range(1, 11)
TRAINING_TAIL = 0.10  # share of each policy's training episodes that ranks it
V2 = "_dayset2"
DAY_SETS = {"v1": "", "v2": "_dayset2", "v3": "_dayset3", "v4": "_dayset4", "v5": "_dayset5"}
NOISE_LEVELS = (25, 75, 105)
#: Fixed before the night run: an early jump is a night among the first ten that raises a room's
#: mean base-table rate by more than 20 %, never undone (the level stays above 1.2 x the pre-jump level).
JUMP_NIGHTS, JUMP_FACTOR = 10, 1.2
LEVEL_GRID = np.arange(600, 1201, 25)  # CO2 levels [ppm] at which a table's rate is averaged

#: arm -> (directory, file prefix) on v1-100d, from the registry; the directory on another
#: day set adds the list's suffix. The order is the order of the report.
ARMS = {key: (REGISTRY[key].folder, REGISTRY[key].prefix) for key in (
    "fixed_rate", "p_only", "linear_dcv", "vent_reset", "pid_derived", "mpc_forecast",
    "llm_step", "llm_tuner", "llm_rules", "llm_lessons", "occupancy_aware")}
#: The per-room PID in ``arms_on``; the registry calls it ``pid_per_room``.
PER_ROOM = "pid_per_room"


def try_score(directory: Path, prefix: str) -> pd.DataFrame | None:
    """The run's per room-day scores, or None while it does not exist."""
    if not (directory / f"{prefix}_co2.csv").exists():
        LOG.info("  (no such run, skipped: %s)", directory.relative_to(RESULTS))
        return None
    return score(directory, prefix)


def people(directory: Path, prefix: str) -> pd.DataFrame:
    frame = pd.read_csv(directory / f"{prefix}_people.csv").set_index(["room", "day"]).sort_index()
    return frame[frame.index.get_level_values("room").isin(VOLUMES)]


def rl_arm(suffix: str) -> pd.DataFrame | None:
    dirs = [RESULTS / f"rl_ppo_policy{s}{suffix}" for s in RL_SEEDS]
    return pooled(dirs, "rl_ppo") if all((d / "rl_ppo_co2.csv").exists() for d in dirs) else None


def per_room_pid(suffix: str) -> pd.DataFrame | None:
    """Each room under the gains selected for it on the protocol days.

    On the protocol days (v1), by cross-fit: each half of a room's days under the gains selected on
    the other half. On the further day sets, the gains selected on v1 days 0-49, as run there.
    """
    from simventurebench.runners.pid_grid import config_tag
    from simventurebench.runners.pid_per_room import CROSSFIT_PICKS, HALVES
    if suffix:
        picks = pd.read_csv(RESULTS / "pid_gain_grid" / "per_room_oracle_split.csv").assign(first=0, end=np.inf)
    else:
        bounds = {label: (first, end) for label, first, end in HALVES}
        picks = pd.read_csv(CROSSFIT_PICKS)
        picks["first"], picks["end"] = zip(*picks.scored_on.map(bounds))
    scored: dict[str, pd.DataFrame | None] = {}
    parts = []
    for p in picks.itertuples():
        tag = config_tag(p.tau_i_min, p.kp_magnitude, p.kd_mode)
        if tag not in scored:
            scored[tag] = try_score(RESULTS / f"pid_gain_grid{suffix}" / tag, "pid")
        run = scored[tag]
        if run is None:
            return None
        room, day = run.index.get_level_values("room"), run.index.get_level_values("day")
        parts.append(run[(room == p.room) & (day >= p.first) & (day < p.end)])
    return pd.concat(parts).sort_index()


def arms_on(suffix: str) -> dict[str, pd.DataFrame]:
    runs = {arm: try_score(RESULTS / (d + suffix), p) for arm, (d, p) in ARMS.items()}
    runs["rl_ppo"], runs[PER_ROOM] = rl_arm(suffix), per_room_pid(suffix)
    return {arm: run for arm, run in runs.items() if run is not None}


def all_arms(per_set: dict[str, dict[str, pd.DataFrame]] | None = None) -> pd.DataFrame:
    """Every arm on the day sets it ran, against PID-Derived on the same room-days.

    Per set: time above the limit over all rooms (descriptive). Pooled over the sets an
    arm ran: time above the limit, outdoor air relative to PID-Derived with its lowest and
    highest set, and the test of record -- the paired difference in time above the limit
    in the meeting rooms by room-day, Wilcoxon, Holm over the arms. PID-PerRoom enters the
    protocol days by cross-fit, on all 100 days. ``per_set`` is ``arms_on`` of every day
    set, if already scored.
    """
    if per_set is None:
        per_set = {name: arms_on(suffix) for name, suffix in DAY_SETS.items()}
    rows = []
    for arm in REGISTRY_ORDER:
        key = PER_ROOM if arm == "pid_per_room" else arm
        sets = {name: runs[key] for name, runs in per_set.items() if key in runs}
        bases = {name: per_set[name]["pid_derived"].loc[run.index] for name, run in sets.items()}
        run, base = pd.concat(sets, names=["set"]), pd.concat(bases, names=["set"])
        relative_air = {name: (sets[name][AIR].mean() / bases[name][AIR].mean() - 1) * 100 for name in sets}
        meeting = (run[PCT] - base[PCT])[run.index.get_level_values("room").isin(MEETING_ROOMS)]
        rows.append({"arm": arm, **{f"pct_{name}": s[PCT].mean() for name, s in sets.items()},
                     "pct_pooled": run[PCT].mean(), "air_pooled": (run[AIR].mean() / base[AIR].mean() - 1) * 100,
                     "air_low": min(relative_air.values()), "air_high": max(relative_air.values()),
                     "gap_meeting": meeting.mean(), "p": paired_p(meeting), "sets": len(sets)})
    table = pd.DataFrame(rows).set_index("arm")
    tested = table.index != "pid_derived"
    table.loc[tested, "p_holm"] = holm(list(table.loc[tested, "p"]))
    table.loc["pid_derived", ["air_pooled", "air_low", "air_high", "gap_meeting", "p"]] = np.nan
    return table


def all_arms_report() -> None:
    LOG.info("\n=== 8. Every arm on the day sets it ran, pooled test of record (Holm over %d arms) ===",
             len(REGISTRY_ORDER) - 1)
    LOG.info(all_arms().round(4).to_string())


def gap_row(run: pd.DataFrame, base: pd.DataFrame) -> dict[str, float]:
    """Paired gaps to the baseline: meeting rooms by room-day and by day, all rooms, outdoor air."""
    base = base.loc[run.index]
    meeting = (run[PCT] - base[PCT]).loc[MEETING_ROOMS]
    by_day = meeting.groupby("day").mean()
    air = (run[AIR] - base[AIR]).groupby("day").mean()
    low, high = bootstrap_interval(air)
    return {"pct": run[PCT].mean(), "air": run[AIR].mean(), "gap_meet": meeting.mean(), "p_roomday": paired_p(meeting),
            "p_day": paired_p(by_day), "gap_all": (run[PCT] - base[PCT]).mean(),
            "p_all": paired_p(run[PCT] - base[PCT]), "d_air": air.mean(), "air_lo": low, "air_hi": high}


def fresh_days() -> None:
    LOG.info("\n=== 1. Fresh days (v2-100d) beside v1-100d; gaps to PID-Derived on the same days ===")
    reference = RESULTS / f"occupancy_aware{V2}"
    expected = people(reference, "occupancy_aware")
    unpaired = [d.name for d in sorted(RESULTS.glob(f"*{V2}")) if (d / next(iter(
        [f.name for f in d.glob("*_people.csv")] or ["none"]))).exists()
        and not people(d, next(d.glob("*_people.csv")).name[:-len("_people.csv")]).equals(expected)]
    LOG.info("pairing on v2: %s", "all runs match the v2 reference" if not unpaired else f"UNPAIRED {unpaired}")
    rows = []
    for label, suffix in (("v1", ""), ("v2", V2)):
        runs = arms_on(suffix)
        base = runs["pid_derived"]
        names = [a for a in runs if a != "pid_derived"]
        stats = {a: gap_row(runs[a], base) for a in names}
        adjusted = dict(zip(names, holm([stats[a]["p_roomday"] for a in names])))
        rows += [{"days": label, "arm": a, **stats[a], "p_holm": adjusted[a]} for a in names]
        rows.append({"days": label, "arm": "pid_derived", "pct": base[PCT].mean(), "air": base[AIR].mean()})
    table = pd.DataFrame(rows).set_index(["arm", "days"]).sort_index()
    LOG.info(table.round(3).to_string())
    LOG.info("Note: v1 PID-PerRoom is scored by cross-fit, each half of the days with the gains selected "
             "on the other half; Holm runs over the arms present in each list.")


def meta_repeats() -> None:
    LOG.info("\n=== 2. LLM-Rules: run of record and repeats (v1-100d) ===")
    rows = []
    for name in ("llm_rules", "llm_rules_repeat2", "llm_rules_repeat3"):
        run = try_score(RESULTS / name, "llm_rules")
        if run is not None:
            by_room = run[PCT].groupby("room").mean()
            rows.append({"run": name, "pct": run[PCT].mean(), "air": run[AIR].mean(),
                         **{f"pct_room{r}": by_room[r] for r in VOLUMES},
                         "samples_above": int(round(run[PCT].sum() / 100 * 55))})
    table = pd.DataFrame(rows).set_index("run")
    LOG.info(table.round(3).to_string())
    if len(table) > 1:
        LOG.info("spread: time above the limit %.3f to %.3f %%, outdoor air %.0f to %.0f m3",
                 table.pct.min(), table.pct.max(), table.air.min(), table.air.max())


def limit_steps(directory: Path, prefix: str) -> int:
    co2 = pd.read_csv(directory / f"{prefix}_co2.csv").set_index(["room", "day"])
    co2 = co2[[c for c in co2.columns if 480 <= int(float(c)) <= 1020]]
    return int((co2.values >= CO2_SCORING_LIMIT).sum())


def override_control() -> None:
    LOG.info("\n=== 3. PID-Derived with LLM-Rules' override (v1-100d) ===")
    base = score(RESULTS / "pid_derived", "pid_derived")
    rows = []
    for label, directory, prefix in (("PID-Derived", "pid_derived", "pid_derived"),
                                     ("PID-Derived + override", "pid_derived_limit_override", "pid_derived"),
                                     ("LLM-Rules (record)", "llm_rules", "llm_rules")):
        run = score(RESULTS / directory, prefix)
        row = {"arm": label, "pct": run[PCT].mean(), "pct_meet": run[PCT].loc[MEETING_ROOMS].mean(),
               "air": run[AIR].mean(), "steps_at_limit": limit_steps(RESULTS / directory, prefix)}
        if label != "PID-Derived":
            g = gap_row(run, base)
            row.update(gap_all=g["gap_all"], p_all=g["p_all"], gap_meet=g["gap_meet"], p_meet=g["p_roomday"])
        rows.append(row)
    override = score(RESULTS / "pid_derived_limit_override", "pid_derived")
    meta = score(RESULTS / "llm_rules", "llm_rules")
    gap = override[PCT] - meta[PCT]
    LOG.info(pd.DataFrame(rows).set_index("arm").round(3).to_string())
    LOG.info("override minus LLM-Rules: %+.3f points over all rooms (p %.3g), %+.0f m3 per room and day",
             gap.mean(), paired_p(gap), (override[AIR] - meta[AIR]).mean())


def rl_selected() -> None:
    LOG.info("\n=== 5. RL policy picked on training reward (mean over the last %d %% of episodes) ===",
             int(TRAINING_TAIL * 100))
    reward = {}
    for s in RL_SEEDS:
        episodes = pd.concat(pd.read_csv(f, skiprows=1) for f in (RESULTS / "rl_policies" / f"policy{s}").glob("*.monitor.csv"))
        episodes = episodes.sort_values("t")
        reward[s] = episodes.r.iloc[-max(1, int(len(episodes) * TRAINING_TAIL)):].mean()
    best = max(reward, key=reward.get)
    LOG.info("rewards: %s", {s: round(float(r), 1) for s, r in sorted(reward.items(), key=lambda kv: -kv[1])})
    for label, suffix in (("v1", ""), ("v2", V2)):
        run = try_score(RESULTS / f"rl_ppo_policy{best}{suffix}", "rl_ppo")
        base = score(RESULTS / f"pid_derived{suffix}", "pid_derived")
        if run is not None:
            g = gap_row(run, base)
            LOG.info("seed %d on %s: %.3f %% above the limit, %.0f m3 (%+.1f %% air against PID-Derived), "
                     "gap meeting rooms %+.3f (p %.3g)", best, label, g["pct"], g["air"],
                     g["d_air"] / base[AIR].mean() * 100, g["gap_meet"], g["p_roomday"])


def table_level(rules: list[dict]) -> float:
    """Mean rate of a base table over LEVEL_GRID; above the last breakpoint the rate is 4 ACH."""
    return float(np.mean([next((r["ach"] for r in rules if c <= r["co2_ceiling"]), 4.0) for c in LEVEL_GRID]))


def early_jumps(run_dir: Path) -> list[tuple[int, int, float, float]]:
    """(room, night, level before, level after) of every early jump in an LLM-Rules run."""
    from simventurebench.llm.strategy_controller import _default_strategy
    log = [json.loads(line) for line in (run_dir / "strategy_log.jsonl").read_text().splitlines()]
    jumps = []
    for room in VOLUMES:
        levels = [table_level([r.model_dump() for r in _default_strategy(room).rules])]
        levels += [table_level(e["rules"]) for e in sorted((e for e in log if e["room"] == room), key=lambda e: e["day"])]
        for night in range(1, JUMP_NIGHTS + 1):
            before = levels[night - 1]
            if levels[night] > JUMP_FACTOR * before and min(levels[night:]) > JUMP_FACTOR * before:
                jumps.append((room, night - 1, before, levels[night]))
                break
    return jumps


def day_set_spread() -> None:
    LOG.info("\n=== 6. Day-set spread of the overnight arms: gaps to PID-Derived on each set of days ===")
    rows = []
    for arm, (directory, prefix) in (("LLM-Tuner", ARMS["llm_tuner"]), ("LLM-Rules", ARMS["llm_rules"]),
                                     ("PID-PerRoom", (None, None))):
        for label, suffix in DAY_SETS.items():
            base = try_score(RESULTS / f"pid_derived{suffix}", "pid_derived")
            run = per_room_pid(suffix) if directory is None else try_score(RESULTS / (directory + suffix), prefix)
            if run is None or base is None:
                continue
            g = gap_row(run, base)
            row = {"arm": arm, "days": label, "pct": g["pct"], "pid_pct": base[PCT].loc[run.index].mean(),
                   "gap_all": g["gap_all"], "p_all": g["p_all"], "gap_meet": g["gap_meet"], "p_meet": g["p_roomday"],
                   "d_air_m3": g["d_air"], "d_air_pct": g["d_air"] / base[AIR].loc[run.index].mean() * 100,
                   "air_lo": g["air_lo"], "air_hi": g["air_hi"]}
            if arm == "LLM-Rules":
                jumps = early_jumps(RESULTS / (directory + suffix))
                row["early_jumps"] = "; ".join(f"room {r} night {n}: {a:.2f}->{b:.2f}" for r, n, a, b in jumps) or "none"
            rows.append(row)
    table = pd.DataFrame(rows).set_index(["arm", "days"])
    LOG.info(table.round(3).to_string())
    for arm in ("LLM-Tuner", "LLM-Rules", "PID-PerRoom"):
        if arm in table.index.get_level_values("arm"):
            sub = table.loc[arm]
            LOG.info("%s over %d sets: air %+.1f to %+.1f %% (median %+.1f %%); gap all rooms %+.3f to %+.3f points",
                     arm, len(sub), sub.d_air_pct.min(), sub.d_air_pct.max(), sub.d_air_pct.median(),
                     sub.gap_all.min(), sub.gap_all.max())


def tuner_noise() -> None:
    LOG.info("\n=== 7. LLM-Tuner under sensor noise against PID-Derived at the same noise (v1-100d) ===")
    rows = []
    for sigma in (0,) + NOISE_LEVELS:
        tag = f"_noise{sigma}" if sigma else ""
        tuner = try_score(RESULTS / f"llm_tuner{tag}", "llm_tuner")
        pid = try_score(RESULTS / f"pid_derived{tag}", "pid_derived")
        if tuner is None or pid is None:
            continue
        g = gap_row(tuner, pid)
        rows.append({"sigma": sigma, "tuner_pct": g["pct"], "pid_pct": pid[PCT].mean(), "gap_all": g["gap_all"],
                     "p_all": g["p_all"], "gap_meet": g["gap_meet"], "p_meet": g["p_roomday"], "tuner_air": g["air"],
                     "pid_air": pid[AIR].mean(), "d_air_pct": g["d_air"] / pid[AIR].mean() * 100})
    LOG.info(pd.DataFrame(rows).set_index("sigma").round(3).to_string())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    np.seterr(all="ignore")
    fresh_days()
    meta_repeats()
    override_control()
    rl_selected()
    day_set_spread()
    tuner_noise()
    all_arms_report()


if __name__ == "__main__":
    main()
