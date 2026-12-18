"""Plant validation: the CO2 update against six Aalborg offices with damper-based airflow and camera head counts.

Second building after ``simventurebench.runners.validate_aalto``. The airflow of each room is interpolated
from its damper position through the measured table of the data article, and the plant is
stepped every 5 min on the measured head counts. Design, inputs and the reading of the
outcome were fixed on 2026-11-20, before the first run (results: docs/simulator.md).

Data: Melgaard, Johra, Nyborg et al. 2024, Data in Brief 54:110326; Zenodo record 10673763,
v3, CC BY 4.0, file ``dataset__2023_02_27__2023_12_31.csv`` in
``validation_data/melgaard2024/`` (git-ignored; download it from the record), checked
against the hash below.

Run from the repo root::

    python -m simventurebench.runners.validate_aalborg
"""
from __future__ import annotations

from simventurebench import paths
import hashlib
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


from simventurebench.sim.archabm.aerosol_model_colorado import AerosolModelColorado  # noqa: E402
from simventurebench.sim.archabm.parameters import Parameters  # noqa: E402
from simventurebench.runners.validate_aalto import EMISSION_L_S, OUTDOOR_PPM, PRESSURE_ATM, TEMPERATURE_C, pool  # noqa: E402
from simventurebench.protocol.ventilation import NATURAL_VENT_ACH  # noqa: E402

LOG = logging.getLogger("validation_aalborg")
DATA_FILE = paths.VALIDATION_DATA / "melgaard2024" / "dataset__2023_02_27__2023_12_31.csv"
ZENODO_RECORD = 10673763
SHA256 = "1c9b6197294e89da864cfac69e0d25165ed95da27a17c318518d0a0e010c5464"
OUTPUT_DIR = paths.RESULTS / "validation_aalborg"
#: Internal floor plans [m2] (Fig. 11 of the article) and floor-to-ceiling height [m] (Fig. 12).
FLOOR_M2 = {"A": 5.46 * 4.56, "B": 5.46 * 4.56, "C": 5.46 * 3.605, "D": 5.46 * 6.695,
            "E": 4.84 * 4.96, "F": 5.22 * 4.96 + 0.325 * 1.43}
CEILING_M = 2.80
#: Measured supply airflow [m3/h] at these damper openings [%] (Table 1 of the article).
DAMPER_PCT = (0.0, 30.0, 60.0, 100.0)
SUPPLY_M3_H = {"A": (79, 136, 174, 246), "B": (94, 141, 186, 229), "C": (79, 111, 159, 212),
               "D": (116, 188, 267, 364), "E": (84, 131, 183, 250), "F": (83, 127, 174, 222)}
AHU_COLUMN = "Ventilation:AHU__active"
AHU_OFF, AHU_NORMAL = 1.0, 14.0
STEP_MIN, MIN_STRETCH_STEPS = 5, 12
STEP_H = STEP_MIN / 60.0
FIT_BEFORE = pd.Timestamp("2023-07-01", tz="Europe/Copenhagen")
FIT_BOUNDS_H = (0.0, 2.0)
BASELINE_PERCENTILE = 5
AGREE_BIAS_SHARE = 0.10


def room_columns(room: str) -> dict[str, str]:
    """Dataset column of each signal of a room."""
    return {"co2": f"Room{room}:Sensor__CO2", "people": f"Room{room}:People__amount",
            "damper": f"Room{room}:Damper__position", "window": f"Room{room}:Window__opened_closed"}


def load_stretches() -> list[pd.DataFrame]:
    """Runs of at least an hour of usable 5-min samples, per room.

    Columns: ``co2`` [ppm], ``people``, ``mechanical_ach`` [1/h], ``room``, ``stretch``.
    """
    if not DATA_FILE.is_file():
        raise SystemExit(f"{DATA_FILE} is missing: run 'simventurebench fetch-data --validation' first")
    if hashlib.sha256(DATA_FILE.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{DATA_FILE.name} differs from the file this validation was designed on")
    columns = ["timestamp", AHU_COLUMN] + [c for r in FLOOR_M2 for c in room_columns(r).values()]
    data = pd.read_csv(DATA_FILE, sep=";", usecols=columns)
    data.index = pd.to_datetime(data.pop("timestamp"), utc=True).dt.tz_convert("Europe/Copenhagen")
    ahu = data[AHU_COLUMN]
    stretches = []
    for room in FLOOR_M2:
        frame = data[list(room_columns(room).values())].set_axis(list(room_columns(room)), axis=1)
        usable = (frame[["co2", "people", "damper"]].notna().all(axis=1) & (frame["window"] == 0)
                  & ahu.isin([AHU_OFF, AHU_NORMAL]))
        flow = np.interp(frame["damper"].fillna(0.0), DAMPER_PCT, SUPPLY_M3_H[room])
        frame["mechanical_ach"] = np.where(ahu == AHU_NORMAL, flow, 0.0) / (FLOOR_M2[room] * CEILING_M)
        step_ok = frame.index.to_series().diff().dt.total_seconds().eq(STEP_MIN * 60)
        run_id = (~usable | ~step_ok).cumsum()
        for number, (_, part) in enumerate(frame[usable].groupby(run_id[usable])):
            if len(part) >= MIN_STRETCH_STEPS:
                stretches.append(part.assign(people=part["people"].round().astype(int), room=room, stretch=number))
    return stretches


def plant_step(co2: float, people: int, total_ach: float, background: float, room: str) -> float:
    """One 5-min step of the production plant (Eq. 1) in a room."""
    model = AerosolModelColorado(Parameters({
        "pressure": PRESSURE_ATM, "CO2_background": background, "CO2_emission_person": EMISSION_L_S}))
    return model.get_risk(Parameters({
        "room_area": FLOOR_M2[room], "room_height": CEILING_M, "room_ventilation_rate": total_ach,
        "recirculated_flow_rate": 0.0, "mask_efficiency": 0.0, "event_duration": STEP_H, "num_people": people,
        "infective_people": 0, "CO2_level": co2, "quanta_level": 0.0, "temperature": TEMPERATURE_C,
        "relative_humidity": 50.0}))[0]


def stretch_sums(stretch: pd.DataFrame, natural_ach: float, background: float) -> dict[str, float]:
    """Error sums of one stretch over all and over the occupied samples, for pooling."""
    room, measured = stretch["room"].iloc[0], stretch["co2"].to_numpy()
    people, total_ach = stretch["people"].to_numpy(), stretch["mechanical_ach"].to_numpy() + natural_ach
    simulated = np.empty(len(stretch))
    simulated[0] = measured[0]
    for i in range(len(stretch) - 1):
        simulated[i + 1] = plant_step(simulated[i], int(people[i]), float(total_ach[i]), background, room)
    error, occupied = simulated - measured, people > 0
    return {"room": room, "fit_half": bool(stretch.index[0] < FIT_BEFORE),
            "n_all": len(error), "sse_all": float(np.sum(error ** 2)), "sum_all": float(np.sum(error)),
            "n_occupied": int(occupied.sum()), "sse_occupied": float(np.sum(error[occupied] ** 2)),
            "sum_occupied": float(np.sum(error[occupied])),
            "excess_occupied": float(np.sum((measured - background)[occupied]))}


def run(stretches: list[pd.DataFrame], natural_ach: float, backgrounds: dict[str, float]) -> pd.DataFrame:
    """Per-stretch sums at one infiltration and one background per room."""
    return pd.DataFrame([stretch_sums(s, natural_ach, backgrounds[s["room"].iloc[0]]) for s in stretches])


def by_room(rows: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Pooled errors per room and over all rooms, with counts in samples of 5 min."""
    result = {room: pool(group) for room, group in rows.groupby("room")}
    result["pooled"] = pool(rows)
    return {key: {("samples" if k == "minutes" else "occupied_samples" if k == "occupied_minutes" else k): v
                  for k, v in stats.items()} for key, stats in result.items()}


def empirical_backgrounds(stretches: list[pd.DataFrame]) -> dict[str, float]:
    """Per room: a low percentile of the measured CO2 over unoccupied samples in normal operation."""
    result = {}
    for room in FLOOR_M2:
        frames = [s for s in stretches if s["room"].iloc[0] == room]
        values = pd.concat([s.loc[(s["people"] == 0) & (s["mechanical_ach"] > 0), "co2"] for s in frames])
        result[room] = float(np.percentile(values, BASELINE_PERCENTILE))
    return result


def fitted_run(stretches: list[pd.DataFrame], default: dict[str, float]) -> dict[str, object]:
    """Infiltration fitted on the samples before July, tested on those from July."""
    fit_set = [s for s in stretches if s.index[0] < FIT_BEFORE]
    test_set = [s for s in stretches if s.index[0] >= FIT_BEFORE]
    fit = minimize_scalar(lambda ach: pool(run(fit_set, ach, default))["rmse_all"], bounds=FIT_BOUNDS_H,
                          method="bounded")
    return {"natural_ach": float(fit.x), "rmse_all_fit_half": float(fit.fun),
            "test": by_room(run(test_set, float(fit.x), default))}


def main() -> None:
    """Run the validation, log the tables and write them to ``results/validation_aalborg/``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    stretches = load_stretches()
    default = {room: OUTDOOR_PPM for room in FLOOR_M2}
    empirical = empirical_backgrounds(stretches)
    primary = by_room(run(stretches, NATURAL_VENT_ACH, default))
    secondary = by_room(run(stretches, NATURAL_VENT_ACH, empirical))
    fitted = fitted_run(stretches, default)
    pooled = primary["pooled"]
    share = pooled["bias_occupied"] / pooled["mean_excess_occupied"]
    verdict = {"rmse_occupied": pooled["rmse_occupied"], "bias_share_of_excess": share,
               "reproduces_mean_level": bool(abs(share) <= AGREE_BIAS_SHARE)}
    volumes = {room: round(area * CEILING_M, 1) for room, area in FLOOR_M2.items()}
    LOG.info("Rooms %s m3; %d stretches, %d samples of %d min\n", volumes, len(stretches),
             sum(map(len, stretches)), STEP_MIN)
    LOG.info("Primary (defaults, nothing fitted) [ppm]:\n%s\n", pd.DataFrame(primary).T.round(1).to_string())
    LOG.info("Background per room from unoccupied samples %s [ppm]:\n%s\n", {k: round(v) for k, v in empirical.items()},
             pd.DataFrame(secondary).T.round(1).to_string())
    LOG.info("Infiltration fitted before July: %.3f 1/h (RMSE there %.1f); from July [ppm]:\n%s\n",
             fitted["natural_ach"], fitted["rmse_all_fit_half"], pd.DataFrame(fitted["test"]).T.round(1).to_string())
    LOG.info("Reading (fixed before the run): %s", verdict)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps({
        "volumes_m3": volumes, "natural_ach": NATURAL_VENT_ACH, "stretches": len(stretches),
        "step_min": STEP_MIN, "primary": primary, "empirical_background_ppm": empirical,
        "secondary_empirical_background": secondary, "fitted": fitted, "reading": verdict}, indent=1))


if __name__ == "__main__":
    main()
