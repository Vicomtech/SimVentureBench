"""Set a run beside the paper's baselines, or beside every arm of the paper's main table.

    svb.compare(result)                             # PID-Derived and Occupancy-Aware
    svb.compare(result, ["Linear-DCV", "MPC-Forecast"])
    svb.compare(result, "paper")                    # every arm of Table 3; needs fetch-data

Each row gives, per room-day, the time above the limit, the outdoor air, the estimated
energy, the time near Occupancy-Aware's CO2 and the actuator travel, each with its 95 %
interval over days; the arm's information level and its share of rates between levels;
and the main table's test: the paired gap to PID-Derived in the meeting rooms, Wilcoxon
signed-rank, Holm-corrected over the table's comparisons.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

import numpy as np
import pandas as pd

from simventurebench import baselines as b
from simventurebench import paths
from simventurebench.analysis.kpi import _ci95, compute_kpis
from simventurebench.analysis.paired import BASELINE, PCT, TEST_ROOMS, holm, paired_gap
from simventurebench.arms import ARMS, MAIN_TEXT_ORDER
from simventurebench.benchmark import LEVEL_TOLERANCE_ACH, Result, run
from simventurebench.interface import snap
from simventurebench.protocol.config import TIMESTEP
from simventurebench.protocol.ventilation import WH_END, WH_START
from simventurebench.scenario import Scenario

REFERENCE = "occupancy_aware"
#: The metrics of every row, means per room-day, each with a ``<metric>_ci95`` half-width.
METRICS: dict[str, str] = {
    PCT: "time above the limit [%]",
    "air_vol_m3": "outdoor air [m³]",
    "energy_kwh": "estimated energy [kWh]",
    "pct_at_target": "time near Occupancy-Aware's CO2 [%]",
    "actuator_travel_ach": "actuator travel [ACH]",
}
#: Paper name -> (arm key, the baselines whose runs make the arm). RL-PPO is the mean of its
#: ten policies, as in the paper.
BASELINES: dict[str, tuple[str, tuple[Callable, ...]]] = {
    ARMS[key].label: (key, factories) for key, factories in (
        ("fixed_rate", (b.FixedRate,)), ("p_only", (b.POnly,)), ("linear_dcv", (b.LinearDCV,)),
        ("vent_reset", (b.VentReset,)), ("pid_derived", (b.PIDDerived,)), ("pid_per_room", (b.PIDPerRoom,)),
        ("mpc_forecast", (b.MPCForecast,)),
        ("rl_ppo", tuple(partial(b.RLPPO, policy=n) for n in range(1, b.N_RL_POLICIES + 1))),
        (REFERENCE, (b.OccupancyAware,)))}
#: Always in the table: the baseline of the test, and the reference the time near it is scored against.
ALWAYS = (ARMS[BASELINE].label, ARMS[REFERENCE].label)
#: Names a result may not take: the table's arm keys and labels, and RL-PPO's policy runs.
RESERVED_NAMES: frozenset[str] = frozenset(
    {*ARMS, *(arm.label for arm in ARMS.values()),
     *(f"{key}_{n}" for key, factories in BASELINES.values() if len(factories) > 1
       for n in range(1, len(factories) + 1))})

_RUNS: dict[tuple[str, int, Scenario], Result] = {}


def compare(result: Result, against: Sequence[str] | str = ALWAYS) -> pd.DataFrame:
    """The run's row beside the baselines' rows, or beside the paper's main table.

    Args:
        result: A run from :func:`simventurebench.run` or :func:`simventurebench.load`.
        against: Paper names of baselines (see :data:`BASELINES`), run under the result's
            scenario and kept in memory for the next call; PID-Derived and Occupancy-Aware
            are always added. Or ``"paper"``: every arm of record of the main table, which
            needs the fetched deposit and a run on the protocol days.

    Returns:
        One row per arm, the result first: the :data:`METRICS` and their ``_ci95``
        half-widths, ``information``, ``off_level_share``, and the test against
        PID-Derived: ``gap_vs_pid_derived`` [percentage points], ``p`` and ``p_holm``.

    Raises:
        ValueError: An unknown baseline, a result named like an arm, a result that is not
            paired with the arms (different occupants), or ``"paper"`` off the protocol.
    """
    _require_distinct_name(result, RESERVED_NAMES)
    if isinstance(against, str):
        if against != "paper":
            raise ValueError(f"against must be a list of baseline names or 'paper', got {against!r}")
        daily, information, off_level, order = _paper_arms(result)
    else:
        daily, information, off_level, order = _baseline_arms(result, against)
    table = _rows(daily, order)
    table["information"] = pd.Series(information)
    table["off_level_share"] = pd.Series(off_level)
    paired_columns = [column for metric in METRICS for column in (metric, f"{metric}_ci95")]
    table = table[paired_columns + [c for c in table.columns if c not in paired_columns]]
    table.index = [ARMS[key].label if key in ARMS else key for key in table.index]
    return table


def _baseline_arms(result: Result, names: Sequence[str]) -> tuple[pd.DataFrame, dict, dict, list[str]]:
    unknown = [name for name in names if name not in BASELINES]
    if unknown:
        raise ValueError(f"unknown baselines {unknown}; choose from {list(BASELINES)}")
    names = list(dict.fromkeys([*names, *ALWAYS]))
    runs, members = {result.name: result}, {}
    for name in names:
        key, factories = BASELINES[name]
        members[key] = [key] if len(factories) == 1 else [f"{key}_{n}" for n in range(1, len(factories) + 1)]
        for label, index in zip(members[key], range(len(factories))):
            runs[label] = _baseline_run(name, index, result.scenario)
    _check_paired({label: r.people for label, r in runs.items()}, REFERENCE)
    _, daily = compute_kpis({label: (r.co2, r.actions, r.people) for label, r in runs.items()},
                            ideal_co2=runs[REFERENCE].co2)
    daily = _pool(daily.reset_index(), members)
    information = {result.name: result.information}
    off_level = {result.name: result.off_level_share}
    for key, labels in members.items():
        information[key] = runs[labels[0]].information
        off_level[key] = float(np.mean([runs[label].off_level_share for label in labels]))
    return daily, information, off_level, [result.name, *members]


def _baseline_run(name: str, index: int, scenario: Scenario) -> Result:
    """A baseline's run under ``scenario``, run once and kept for later calls."""
    cached = (name, index, scenario)
    if cached not in _RUNS:
        key, factories = BASELINES[name]
        _RUNS[cached] = run(factories[index], scenario, name=key)
    return _RUNS[cached]


def paper_mode_problem(scenario: Scenario) -> str | None:
    """Why ``compare(result, "paper")`` cannot take a run under ``scenario``; None if it can."""
    if not (scenario.is_protocol and scenario.day_set == "v1"):
        return ("the main table's arms ran on the protocol's 100 days (Scenario() with its defaults); "
                "compare with baselines for other scenarios")
    if not (paths.RESULTS / "MANIFEST.sha256").exists():
        return f"the paper's runs are not in {paths.RESULTS}; run 'simventurebench fetch-data' first"
    return None


def _paper_arms(result: Result) -> tuple[pd.DataFrame, dict, dict, list[str]]:
    problem = paper_mode_problem(result.scenario)
    if problem:
        raise ValueError(problem)
    from simventurebench.analysis.main_table import RL_ARM, build, load_arms, split_replicates

    runs, family = _paper_step(load_arms)
    _require_distinct_name(result, set(runs))
    runs[result.name], family[result.name] = (result.co2, result.actions, result.people), "result"
    _check_paired({label: frames[2] for label, frames in runs.items()}, REFERENCE)
    daily, replicates = split_replicates(_paper_step(build, runs, family))
    information = {key: ("true_state" if key == REFERENCE else "sensor") for key in MAIN_TEXT_ORDER}
    off_level = {key: _off_level_share(runs[key][1]) for key in MAIN_TEXT_ORDER if key in runs}
    off_level[RL_ARM] = float(np.mean([_off_level_share(runs[label][1]) for label in replicates.run.unique()]))
    information[result.name], off_level[result.name] = result.information, result.off_level_share
    return daily, information, off_level, [result.name, *MAIN_TEXT_ORDER]


def _paper_step(step: Callable, *args: object) -> object:
    """A step of the paper's main table, which stops its own pipeline with SystemExit."""
    try:
        return step(*args)
    except SystemExit as stop:
        raise ValueError(f"the paper's runs in {paths.RESULTS} are incomplete or unpaired: {stop}") from None


def _rows(daily: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    """Means per room-day with their 95 % intervals over days, and the test against PID-Derived."""
    table = daily.groupby("run")[list(METRICS)].mean().loc[order]
    per_day = daily.groupby(["run", "day"])[list(METRICS)].mean()
    for metric in METRICS:
        table[f"{metric}_ci95"] = [_ci95(per_day.loc[arm, metric].to_numpy())[1] for arm in order]
    tested = [arm for arm in order if arm != BASELINE]
    if set(TEST_ROOMS) <= set(daily.room):
        gaps = {arm: paired_gap(daily, arm) for arm in tested}
        table["gap_vs_pid_derived"] = pd.Series({arm: gap for arm, (gap, _) in gaps.items()})
        table["p"] = pd.Series({arm: p for arm, (_, p) in gaps.items()})
        table["p_holm"] = pd.Series(dict(zip(tested, holm([gaps[arm][1] for arm in tested]))))
    else:  # the test needs both meeting rooms
        table["gap_vs_pid_derived"] = table["p"] = table["p_holm"] = np.nan
    return table


def _pool(daily: pd.DataFrame, members: dict[str, list[str]]) -> pd.DataFrame:
    """Each arm made of several runs as one arm: a room-day's KPIs averaged over its runs."""
    pooled = [daily[~daily.run.isin([label for labels in members.values() if len(labels) > 1 for label in labels])]]
    for key, labels in members.items():
        if len(labels) > 1:
            kpis = daily[daily.run.isin(labels)].groupby(["room", "day"], as_index=False).mean(numeric_only=True)
            pooled.append(kpis.assign(run=key))
    return pd.concat(pooled, ignore_index=True)


def _check_paired(people: dict[str, pd.DataFrame], reference: str) -> None:
    """Refuse runs whose occupants differ from the reference's: they are not paired."""
    expected = people[reference].sort_index()
    differing = [label for label, frame in people.items()
                 if not (frame.sort_index().index.equals(expected.index)
                         and np.array_equal(frame.sort_index().to_numpy(), expected.to_numpy()))]
    if differing:
        raise ValueError(f"not paired: the occupants of {differing} differ from {reference}'s; "
                         "compare only runs on the same scenario")


def _require_distinct_name(result: Result, taken: set[str]) -> None:
    if result.name in taken:
        raise ValueError(f"the result is named {result.name!r} like an arm of the table; "
                         "run it with another name")


def _off_level_share(actions: pd.DataFrame) -> float:
    """Share of a saved run's working-hours decisions that lie between the 17 levels."""
    # A decision taken at minute m in working hours is logged at m + TIMESTEP.
    decisions = actions[[c for c in actions.columns if WH_START < c <= WH_END + TIMESTEP]].to_numpy().ravel()
    return float(np.mean([abs(rate - snap(rate)) > LEVEL_TOLERANCE_ACH for rate in decisions]))
