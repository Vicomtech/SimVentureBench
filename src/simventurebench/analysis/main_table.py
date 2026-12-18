"""Build the main table's per-room-day KPIs: every 100-day arm, one paired frame.

The figures and the supplement need one table spanning the classical and the LLM arms.
This is that join, for the arms that ran the full protocol, the LLM arms with their methods
of record: rooms 1/6/9/14, the 100 seeded days of ``v1-100d``, 10-min steps. RL enters as the per-room-day mean
of its replicates, ten independently trained policies (:data:`RL_REPLICATES`).

**Paired by construction, and checked.** Every arm runs the same seeded
occupancy, which is what licenses paired tests. The build asserts it: the
people matrices must be identical across arms, or it stops.

**Scored once, against one reference.** All arms go through a single
:func:`compute_kpis` call at :data:`CO2_SCORING_LIMIT`, binned against the
clairvoyant run -- the same pipeline as the development tables, so their published
figures are reproducible from this file (checked on every build).

**Occupancy covariates ride along**: occupancy mean, variance and peak per
room-day over working hours, and room volume. Volume is a relabelling of room
identity with four rooms -- use room as the fixed effect, not volume.

**The per-room PID oracle is a 100-day arm, by cross-fit.** The oracle is a
*selection* over the PID gain grid. Rooms do not interact, so each room's trajectory
under any grid gain is already on disk; the build assembles each room's 100 days from
two picks -- days 50-99 under the gain picked on days 0-49, days 0-49 under the gain
picked on days 50-99 (``per_room_oracle_crossfit.csv``) -- so that every day is scored
out of sample, and checks the assembly against that file.

Not in the table:

* RL runs of the original environment: trained on the pre-fix plant, unpaired days.
* The reflection test: 10-day windows with their own tables.

Run from the repo root::

    python -m simventurebench.analysis.main_table
"""
from __future__ import annotations

from simventurebench import paths
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


from simventurebench.runners import pid_grid as tune_pid
from simventurebench.analysis.kpi import ROOM_VOLUMES, compute_kpis
from simventurebench.runners.pid_per_room import CROSSFIT_PICKS, HALVES
from simventurebench.analysis.runs import load_run
from simventurebench.runners.classical import ARMS as CLASSICAL_ARMS
from simventurebench.arms import ARMS
from simventurebench.protocol.config import N_DAYS, ROOMS
from simventurebench.protocol.ventilation import CO2_SCORING_LIMIT, WH_END, WH_START

RESULTS = paths.RESULTS
REFERENCE = "occupancy_aware"
DEFAULT_OUT = RESULTS / "main_table_daily.csv"
ORACLE = "pid_per_room"

#: The single-run LLM arms of record: key -> (directory, file prefix), from the registry.
LLM_ARMS: dict[str, tuple[Path, str]] = {
    key: (RESULTS / arm.folder, f"{arm.prefix}_")
    for key, arm in ARMS.items() if arm.family == "llm" and arm.folder}

REPLICATE_FAMILY = "replicate"

#: RL trained in-house on the corrected plant (src/simventurebench/runners/train_rl.py). Training is stochastic,
#: so the arm is ten policies from ten training seeds, pooled into one row per room-day
#: (their mean KPIs); the replicates' own rows go to a sidecar CSV. Every
#: policy trained is in the list: seeds 4-10 were added on 2026-10-01 under that rule,
#: after seed 2 came out 500 m³ from seeds 1 and 3.
RL_ARM = "rl_ppo"
RL_TRAINING_SEEDS = tuple(range(1, 11))
RL_REPLICATES: dict[str, Path] = {
    f"{RL_ARM}_policy{n}": RESULTS / f"{CLASSICAL_ARMS[RL_ARM].subdir}_policy{n}" for n in RL_TRAINING_SEEDS}

#: Pooled arm -> (its family, its replicates).
POOLED: dict[str, tuple[str, tuple[str, ...]]] = {
    # "classical", as docs/arms.md lists it: a non-LLM arm, and the figures' third hue is taken.
    RL_ARM: ("classical", tuple(RL_REPLICATES)),
}
REPLICATES_SUFFIX = "_replicates"

#: Figures published from these runs by other code paths (arm, KPI, figure as
#: printed). Strings, because the printed digits set the tolerance -- a
#: float would turn "10.50" into 10.5 and loosen the check tenfold. A build that
#: cannot reproduce them has scored something differently.
PUBLISHED: tuple[tuple[str, str, str], ...] = (
    ("pid_derived", "pct_time_above_limit", "0.07"),
    ("pid_derived", "vent_ach_h", "10.50"),
    ("mpc_forecast", "pct_time_above_limit", "0.22"),
    ("linear_dcv", "vent_ach_h", "16.86"),
    ("llm_lessons", "pct_time_above_limit", "1.48"),
    ("llm_lessons", "vent_ach_h", "11.41"),
    ("llm_lessons", "pct_at_target", "63.7"),
    ("llm_tuner", "pct_time_above_limit", "0.09"),
    ("llm_tuner", "vent_ach_h", "10.33"),
    ("llm_rules", "pct_time_above_limit", "0.036"),
    ("llm_rules", "vent_ach_h", "11.95"),
    ("occupancy_aware", "vent_ach_h", "9.93"),
    ("llm_step", "pct_time_above_limit", "4.89"),
)

SHOWN = ["pct_time_above_limit", "exceedance_ppm_min", "vent_ach_h", "energy_kwh",
         "pct_at_target", "pct_over_ventilated", "actuator_travel_ach"]


def load_arms() -> tuple[dict[str, tuple], dict[str, str]]:
    """Every arm's (co2, actions, people) frames, and each arm's family."""
    runs, family = {}, {}
    for arm, spec in CLASSICAL_ARMS.items():
        if arm == RL_ARM:
            continue  # enters through its replicates below
        runs[arm] = load_run(str(RESULTS / spec.subdir), prefix=f"{spec.tag}_", rooms=ROOMS)
        family[arm] = "reference" if arm == REFERENCE else "classical"
    runs[ORACLE], family[ORACLE] = oracle_crossfit_run(), "classical"
    for arm, (directory, prefix) in LLM_ARMS.items():
        runs[arm] = load_run(str(directory), prefix=prefix, rooms=ROOMS)
        family[arm] = "llm"
    for replicate, directory in RL_REPLICATES.items():
        runs[replicate] = load_run(str(directory), prefix=f"{CLASSICAL_ARMS[RL_ARM].tag}_", rooms=ROOMS)
        family[replicate] = REPLICATE_FAMILY
    for arm, (co2, _, _) in runs.items():
        if len(co2) != len(ROOMS) * N_DAYS:
            sys.exit(f"{arm}: {len(co2)} room-days, expected {len(ROOMS) * N_DAYS}")
    return runs, family


def oracle_crossfit_run() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The per-room oracle on all 100 days: each half of a room's days under the gain picked on the other half."""
    days = {label: (first, end) for label, first, end in HALVES}
    parts: list[list[pd.DataFrame]] = [[], [], []]
    for pick in pd.read_csv(CROSSFIT_PICKS).itertuples():
        tag = tune_pid.config_tag(pick.tau_i_min, pick.kp_magnitude, pick.kd_mode)
        first, end = days[pick.scored_on]
        frames = load_run(str(tune_pid.RESULTS_DIR / tag), prefix="pid_", rooms=[pick.room])
        for part, frame in zip(parts, frames):
            day = frame.index.get_level_values("day")
            part.append(frame[(day >= first) & (day < end)])
    return tuple(pd.concat(part).sort_index() for part in parts)


def check_crossfit(table: pd.DataFrame) -> list[str]:
    """Differences between the assembled oracle and the scored means of its cross-fit picks."""
    days = {label: (first, end) for label, first, end in HALVES}
    oracle = table[table.run == ORACLE]
    mismatches = []
    for pick in pd.read_csv(CROSSFIT_PICKS).itertuples():
        first, end = days[pick.scored_on]
        built = oracle[(oracle.room == pick.room) & (oracle.day >= first) & (oracle.day < end)]
        for kpi, expected in (("pct_time_above_limit", pick.test_pct), ("vent_ach_h", pick.test_ach)):
            if not np.isclose(built[kpi].mean(), expected):
                mismatches.append(f"room {pick.room}, days {pick.scored_on}: built {built[kpi].mean():.4f}, "
                                  f"picks file {expected:.4f} ({kpi})")
    return mismatches


def assert_paired(runs: dict[str, tuple]) -> None:
    """Stop unless every arm saw the same occupancy -- the paired design's premise."""
    reference = runs[REFERENCE][2]
    differing = [arm for arm, (_, _, people) in runs.items()
                 if not people.sort_index().equals(reference.sort_index())]
    if differing:
        sys.exit(f"occupancy differs from {REFERENCE} in: {differing} -- not a paired design")


def occupancy_covariates(people: pd.DataFrame) -> pd.DataFrame:
    """Per room-day occupancy mean, variance and peak over working hours."""
    hours = people[[c for c in people.columns if WH_START <= int(c) <= WH_END]]
    return pd.DataFrame({"occ_mean": hours.mean(axis=1),
                         "occ_var": hours.var(axis=1),
                         "occ_peak": hours.max(axis=1)})


def build(runs: dict[str, tuple], family: dict[str, str]) -> pd.DataFrame:
    """Score every arm in one call and attach the covariates."""
    _, daily = compute_kpis(runs, co2_limit=CO2_SCORING_LIMIT, ideal_co2=runs[REFERENCE][0])
    daily = daily.reset_index()
    daily["family"] = daily["run"].map(family)
    daily["room_volume_m3"] = daily["room"].map(ROOM_VOLUMES)
    daily = pd.concat([daily, pool_replicates(daily)], ignore_index=True)
    covariates = occupancy_covariates(runs[REFERENCE][2]).reset_index()
    return daily.merge(covariates, on=["room", "day"], how="left", validate="many_to_one")


def pool_replicates(daily: pd.DataFrame) -> pd.DataFrame:
    """Each replicated arm as one arm: a room-day's KPIs averaged over its replicates."""
    kpis = list(daily.select_dtypes("number").columns.drop(["room", "day"]))
    pooled = []
    for arm, (family, members) in POOLED.items():
        replicates = daily[daily.run.isin(members)]
        pooled.append(replicates.groupby(["room", "day"], as_index=False)[kpis].mean()
                      .assign(run=arm, family=family))
    return pd.concat(pooled, ignore_index=True)


def split_replicates(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(the arms, the replicates behind the pooled arms)."""
    is_replicate = table.family == REPLICATE_FAMILY
    return table[~is_replicate], table[is_replicate]


def check_published(table: pd.DataFrame) -> list[str]:
    """Differences between this build and the figures published from the same runs."""
    means = table.groupby("run")[sorted({kpi for _, kpi, _ in PUBLISHED})].mean()
    return [f"{arm} {kpi}: built {means.loc[arm, kpi]:.3f}, published {figure}"
            for arm, kpi, figure in PUBLISHED
            if abs(means.loc[arm, kpi] - float(figure)) > _half_unit(figure)]


def _half_unit(figure: str) -> float:
    """Half a unit in the last printed digit: "4.89" -> 0.005, "63.2" -> 0.05."""
    decimals = len(figure.split(".")[1]) if "." in figure else 0
    return 0.5 * 10 ** -decimals


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=str(DEFAULT_OUT),
                        help="per-room-day CSV to write; the replicates' rows go beside it "
                             f"with a {REPLICATES_SUFFIX!r} suffix")
    args = parser.parse_args()
    out = Path(args.out)

    runs, family = load_arms()
    assert_paired(runs)
    table, replicates = split_replicates(build(runs, family))
    fail_on(check_published(table), "the published figures")
    fail_on(check_crossfit(table), "the per-room oracle's cross-fit picks")

    table.to_csv(out, index=False)
    replicates_out = out.with_name(f"{out.stem}{REPLICATES_SUFFIX}{out.suffix}")
    replicates.to_csv(replicates_out, index=False)
    pd.set_option("display.width", 200)
    print(f"{table.run.nunique()} arms x {len(ROOMS)} rooms x {N_DAYS} days = {len(table)} room-days, "
          f"paired (identical occupancy), limit {CO2_SCORING_LIMIT:.0f} ppm; "
          f"{len(PUBLISHED)} published figures reproduced")
    summarise(table)
    print(f"\n{' and '.join(POOLED)} is the mean of its replicates:")
    print(replicates.groupby("run")[SHOWN].mean().round(3).to_string())
    print(f"\nwrote {out}\n      {replicates_out}")


def fail_on(mismatches: list[str], what: str) -> None:
    """Stop the build if it does not reproduce figures scored elsewhere."""
    if mismatches:
        sys.exit(f"does not reproduce {what}:\n  " + "\n  ".join(mismatches))


def summarise(table: pd.DataFrame) -> None:
    """Arm means of the shown KPIs, grouped by family."""
    order = table.groupby("run")["family"].first().sort_values().index
    print(table.groupby("run")[SHOWN].mean().loc[order].round(2).to_string())


if __name__ == "__main__":
    main()
