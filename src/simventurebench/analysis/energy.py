"""Where each arm's derived energy goes -- conditioning vs fan, and what switching costs.

Li & Cai's Eq. 19 (:func:`simventurebench.analysis.kpi.energy_kwh_per_step`) is split
per room-day into:

* the **thermal term**, linear in m³ of mechanical air -- ``air_vol_m3`` rescaled, so it
  ranks arms exactly as air does;
* the **fan term** at the published exponent 2, and at the affinity-law cube as a
  sensitivity;
* the fan term had the same daily air come at a **constant rate** over working hours. It
  is the convexity floor, and what an arm pays above it is its switching cost. The
  constant rate is off the 0.25-ACH grid and ignores occupancy: it bounds, it is not an
  achievable controller.

Plus the air allocation per room, m³ vs ACH·h (Fig 1 moved to m³ on 2026-09-29).

Every arm of Table 1, loaded by ``analysis.main_table.load_arms``; RL pooled per room-day as
there. The split must add back up to ``main_table_daily.csv``'s ``energy_kwh`` or the
script stops.

Run from the repo root::

    python -m simventurebench.analysis.energy
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


from simventurebench.analysis.main_table import (DEFAULT_OUT, REPLICATE_FAMILY, ROOMS, load_arms,
                                  pool_replicates)
from simventurebench.analysis.kpi import FAN_DESIGN_ACH, LI_CAI_FAN_EXPONENT, ROOM_VOLUMES, energy_kwh_per_step
from simventurebench.protocol.ventilation import WH_END, WH_START

AFFINITY_EXPONENT = 3.0
FAN_TERMS = {"fan": LI_CAI_FAN_EXPONENT, "fan_cube": AFFINITY_EXPONENT}
TABLE_KPIS = ["energy_kwh", "air_vol_m3", "vent_ach_h", "actuator_travel_ach", "family"]


def split_room(actions_wh: np.ndarray, room: int, dt_h: float) -> dict[str, np.ndarray]:
    """Per-day thermal and fan energy [kWh] of one room, as driven and at constant rate."""
    volume = ROOM_VOLUMES[room]
    design = FAN_DESIGN_ACH  # the fan's sizing, as analysis.kpi._energy_kpi
    constant = np.broadcast_to(actions_wh.mean(axis=1, keepdims=True), actions_wh.shape)

    def energy(ach: np.ndarray, design_ach: float, exponent: float) -> np.ndarray:
        return energy_kwh_per_step(ach, volume, design_ach, dt_h, exponent).sum(axis=1)

    thermal = energy(actions_wh, 0.0, LI_CAI_FAN_EXPONENT)  # design 0 disables the fan term
    parts = {"thermal_kwh": thermal}
    for term, exponent in FAN_TERMS.items():  # the constant twin moves the same air: same thermal
        parts[f"{term}_kwh"] = energy(actions_wh, design, exponent) - thermal
        parts[f"{term}_const_kwh"] = energy(constant, design, exponent) - thermal
    return parts


def split_all(runs: dict[str, tuple]) -> pd.DataFrame:
    """Every run's per-room-day split over working hours, the window ``compute_kpis`` scores."""
    records = []
    for arm, (_, actions, _) in runs.items():
        for room in ROOMS:
            frame = actions.xs(room, level="room").astype(float)
            cols = [c for c in frame.columns if WH_START <= c <= WH_END]
            parts = split_room(frame[cols].values, room, (cols[1] - cols[0]) / 60)
            records.append(pd.DataFrame({"run": arm, "room": room, "day": frame.index, **parts}))
    return pd.concat(records, ignore_index=True)


def with_table(split: pd.DataFrame, family: dict[str, str]) -> pd.DataFrame:
    """Replicated arms pooled as in Table 1, joined to its KPIs; stops unless the parts add up."""
    split = split.assign(family=split.run.map(family))
    split = pd.concat([split[split.family != REPLICATE_FAMILY], pool_replicates(split)],
                      ignore_index=True).drop(columns="family")
    table = pd.read_csv(DEFAULT_OUT)[["run", "room", "day", *TABLE_KPIS]]
    merged = split.merge(table, on=["run", "room", "day"], how="inner", validate="one_to_one")
    if len(merged) != len(table):
        sys.exit(f"split covers {len(merged)} of the table's {len(table)} room-days")
    if not np.allclose(merged.thermal_kwh + merged.fan_kwh, merged.energy_kwh):
        sys.exit("thermal + fan does not reproduce the table's energy_kwh")
    return merged


def per_arm(daily: pd.DataFrame) -> pd.DataFrame:
    """Per-room-day means, the fan share, and each fan term's premium over constant rate."""
    sums = daily.groupby("run").sum(numeric_only=True)
    arms = daily.groupby("run")[["energy_kwh", "thermal_kwh", "fan_kwh", "fan_const_kwh",
                                 "air_vol_m3", "actuator_travel_ach"]].mean()
    arms["fan_share_pct"] = 100 * sums.fan_kwh / sums.energy_kwh
    for term in FAN_TERMS:
        arms[f"{term}_premium_pct"] = 100 * (sums[f"{term}_kwh"] / sums[f"{term}_const_kwh"] - 1)
    arms["energy_cube_kwh"] = (daily.thermal_kwh + daily.fan_cube_kwh).groupby(daily.run).mean()
    arms["rank_sq"] = arms.energy_kwh.rank().astype(int)
    arms["rank_cube"] = arms.energy_cube_kwh.rank().astype(int)
    return arms.sort_values("energy_kwh")


def allocation(daily: pd.DataFrame) -> pd.DataFrame:
    """Each arm's air per room: ACH·h and m³ per room-day, and the room's share of the m³."""
    rooms = daily.pivot_table(index="run", columns="room", values=["vent_ach_h", "air_vol_m3"])
    share = 100 * rooms["air_vol_m3"].div(rooms["air_vol_m3"].sum(axis=1), axis=0)
    return pd.concat({"ach_h": rooms["vent_ach_h"], "m3": rooms["air_vol_m3"],
                      "m3_share_pct": share}, axis=1)


def main() -> None:
    """CLI entry point."""
    runs, family = load_arms()
    daily = with_table(split_all(runs), family)
    arms = per_arm(daily)
    pd.set_option("display.width", 220)
    print(f"{daily.run.nunique()} arms x {len(ROOMS)} rooms, {len(daily)} room-days; "
          "thermal + fan reproduces energy_kwh on every room-day\n")
    print(arms.round(2).to_string())
    print("\nair allocation per room (per room-day means):")
    print(allocation(daily).loc[arms.index].round(1).to_string())
    switching = daily.fan_kwh - daily.fan_const_kwh
    across = spearmanr(arms.actuator_travel_ach, arms.fan_premium_pct)
    within = spearmanr(daily.actuator_travel_ach, switching)
    print(f"\nswitching cost vs actuator travel, Spearman: across arms rho = {across.statistic:.2f} "
          f"(p = {across.pvalue:.2g}, n = {len(arms)}); per room-day rho = {within.statistic:.2f} "
          f"(n = {len(daily)})")


if __name__ == "__main__":
    main()
