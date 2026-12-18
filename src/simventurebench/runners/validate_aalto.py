"""Plant validation: the CO2 update against a laboratory office with measured airflow and head counts.

An earlier validation case could not separate the corrected and the
original CO2 update, because its data hold neither a head count nor the air exchange. The
Aalto set measures both, per minute, in a 21.9 m3 room for up to four people. This script
runs both updates on the measured inputs and reports the error against the measured CO2.
Design, inputs and the reading of the outcome were fixed on 2026-11-20, before the first
run (results: docs/simulator.md).

Data: Mikala, Xu & Huotari, "Indoor occupancy ground truth dataset with variable
ventilation", Zenodo record 18299691, v1.0, CC BY 4.0, copied to
``validation_data/aalto2026/`` and checked against the hashes below.

Run from the repo root::

    python -m simventurebench.runners.validate_aalto
"""
from __future__ import annotations

from simventurebench import paths
import hashlib
import json
import logging
import math
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


from simventurebench.sim.archabm.aerosol_model_colorado import AerosolModelColorado  # noqa: E402
from simventurebench.sim.archabm.parameters import Parameters  # noqa: E402
from simventurebench.protocol.ventilation import NATURAL_VENT_ACH  # noqa: E402

LOG = logging.getLogger("validation_aalto")
DATA_DIR = paths.VALIDATION_DATA / "aalto2026"
ZENODO_RECORD = 18299691
OUTPUT_DIR = paths.RESULTS / "validation_aalto"
SHA256 = {
    "training_data_1.csv": "83e269aaf9ebfcb2bc6c449a3153c81d7fd38080271f3b33d618e274e1e74558",
    "training_data_2.csv": "cbec60981fdb3cccbf865750d3ee1afb289f64aea9f64fb8d8a3719380810909",
    "ventilation_test.csv": "bf0617f9c273e64f100f2e9303e4104d5346ebab1c3060fa8a9cc88850e596b2",
}
FIT_FILE = "training_data_2.csv"
#: Room of the dataset record [m]: length, width, height.
ROOM_M = (3.0, 2.71, 2.69)
VOLUME_M3 = math.prod(ROOM_M)
#: The simulator's defaults, as in the benchmark.
EMISSION_L_S, PRESSURE_ATM, TEMPERATURE_C, OUTDOOR_PPM = 0.005, 0.95, 20.0, 415.0
MAX_GAP_MIN, MIN_STRETCH_MIN = 5, 60
FIT_BOUNDS_H = (0.0, 2.0)
SENSOR_ACCURACY_PPM = 30.0
#: Reading fixed before the run: RMSE over the occupied minutes and |bias| as a share of the mean excess.
AGREE_RMSE_PPM, AGREE_BIAS_SHARE = 2 * SENSOR_ACCURACY_PPM, 0.10
#: Exploratory checks, added after the first result.
LAGS_MIN, BLOCK_MIN, EFFECTIVENESS_BOUNDS = 5, 10, (0.3, 1.5)
MINUTE_H = 1.0 / 60.0
LITRES_PER_S_TO_M3_PER_H = 3.6
Update = Callable[[float, int, float, float, float], float]


def load_stretches() -> list[pd.DataFrame]:
    """Gap-free stretches of at least an hour on a one-minute grid.

    Columns: ``co2`` [ppm], ``people``, ``mechanical_ach`` [1/h], ``supply_co2`` [ppm, NaN if
    not logged], ``file``, ``stretch``.
    """
    missing = [name for name in SHA256 if not (DATA_DIR / name).is_file()]
    if missing:
        raise SystemExit(f"{DATA_DIR} lacks {', '.join(missing)}: run 'simventurebench fetch-data --validation' first")
    stretches = []
    for name, digest in SHA256.items():
        raw = (DATA_DIR / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"{name} differs from the file this validation was designed on")
        data = pd.read_csv(DATA_DIR / name, parse_dates=["time"]).set_index("time")
        frame = pd.DataFrame({
            "co2": data["Room CO2 (ppm)"],
            "people": data["Occupant count"],
            "mechanical_ach": data["Supply airflow (l/s)"].clip(lower=0) * LITRES_PER_S_TO_M3_PER_H / VOLUME_M3,
            "supply_co2": data.get("Supply air CO2 (ppm)", pd.Series(np.nan, index=data.index)),
        })
        gap_min = frame.index.to_series().diff().dt.total_seconds().div(60)
        for number, (_, part) in enumerate(frame.groupby((gap_min > MAX_GAP_MIN).cumsum())):
            grid = pd.date_range(part.index[0], part.index[-1], freq="min")
            if len(grid) < MIN_STRETCH_MIN:
                continue
            part = part.reindex(grid).interpolate(limit_area="inside")
            part["people"] = part["people"].round().astype(int)
            stretches.append(part.assign(file=name, stretch=number))
    return stretches


def corrected_update(co2: float, people: int, total_ach: float, hours: float, background: float) -> float:
    """One step of the production plant (Eq. 1, the exact end-of-interval solution)."""
    model = AerosolModelColorado(Parameters({
        "pressure": PRESSURE_ATM, "CO2_background": background, "CO2_emission_person": EMISSION_L_S}))
    return model.get_risk(Parameters({
        "room_area": ROOM_M[0] * ROOM_M[1], "room_height": ROOM_M[2],
        "room_ventilation_rate": total_ach, "recirculated_flow_rate": 0.0, "mask_efficiency": 0.0,
        "event_duration": hours, "num_people": people, "infective_people": 0, "CO2_level": co2,
        "quanta_level": 0.0, "temperature": TEMPERATURE_C, "relative_humidity": 50.0}))[0]


def original_update(co2: float, people: int, total_ach: float, hours: float, background: float) -> float:
    """One step of the plant before the fix of 2026-09-16: the generation term is the event average."""
    emission = EMISSION_L_S * people / PRESSURE_ATM * (273.15 + TEMPERATURE_C) / 273.15
    decay = math.exp(-total_ach * hours)
    average_share = 1 - (1 - decay) / (total_ach * hours)
    return (emission * LITRES_PER_S_TO_M3_PER_H / total_ach / VOLUME_M3 * average_share * 1e6
            + decay * (co2 - background) + background)


UPDATES: dict[str, Update] = {"corrected": corrected_update, "original_minute": original_update}


def backgrounds(stretch: pd.DataFrame, mode: str) -> np.ndarray:
    """Background CO2 per minute: the simulator's 415 ppm, or the measured supply air."""
    if mode == "default":
        return np.full(len(stretch), OUTDOOR_PPM)
    return stretch["supply_co2"].ffill().bfill().to_numpy()


def simulate(stretch: pd.DataFrame, update: Update, natural_ach: float, background: np.ndarray) -> np.ndarray:
    """CO2 at every minute of a stretch, started at its measured value."""
    people = stretch["people"].to_numpy()
    total_ach = stretch["mechanical_ach"].to_numpy() + natural_ach
    co2 = np.empty(len(stretch))
    co2[0] = stretch["co2"].iloc[0]
    for i in range(len(stretch) - 1):
        co2[i + 1] = update(co2[i], int(people[i]), float(total_ach[i]), MINUTE_H, float(background[i]))
    return co2


def stretch_sums(stretch: pd.DataFrame, model: str, natural_ach: float, mode: str) -> dict[str, float]:
    """Sums of errors over all and over the occupied minutes, for pooling across stretches."""
    background = backgrounds(stretch, mode)
    measured = stretch["co2"].to_numpy()
    error = simulate(stretch, UPDATES[model], natural_ach, background) - measured
    occupied = stretch["people"].to_numpy() > 0
    return {"file": stretch["file"].iloc[0], "stretch": int(stretch["stretch"].iloc[0]),
            "n_all": len(error), "sse_all": float(np.sum(error ** 2)), "sum_all": float(np.sum(error)),
            "n_occupied": int(occupied.sum()), "sse_occupied": float(np.sum(error[occupied] ** 2)),
            "sum_occupied": float(np.sum(error[occupied])),
            "excess_occupied": float(np.sum((measured - background)[occupied]))}


def pool(rows: pd.DataFrame) -> dict[str, float]:
    """RMSE and mean bias [ppm] over all and over the occupied minutes, and the mean measured excess."""
    n_all, n_occ = rows["n_all"].sum(), rows["n_occupied"].sum()
    return {"rmse_all": math.sqrt(rows["sse_all"].sum() / n_all), "bias_all": rows["sum_all"].sum() / n_all,
            "rmse_occupied": math.sqrt(rows["sse_occupied"].sum() / n_occ),
            "bias_occupied": rows["sum_occupied"].sum() / n_occ,
            "mean_excess_occupied": rows["excess_occupied"].sum() / n_occ,
            "minutes": int(n_all), "occupied_minutes": int(n_occ)}


def run(stretches: list[pd.DataFrame], model: str, natural_ach: float, mode: str) -> pd.DataFrame:
    """Per-stretch sums of one model at one infiltration and background."""
    return pd.DataFrame([stretch_sums(s, model, natural_ach, mode) for s in stretches])


def by_file(rows: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Pooled errors per file and over all files."""
    result = {name: pool(group) for name, group in rows.groupby("file")}
    result["pooled"] = pool(rows)
    return result


def fixed_runs(stretches: list[pd.DataFrame]) -> dict[str, dict]:
    """Primary run (simulator defaults) and the supply-air background, nothing fitted."""
    with_supply = [s for s in stretches if s["supply_co2"].notna().any()]
    results = {}
    for model in UPDATES:
        results[f"{model}/default"] = by_file(run(stretches, model, NATURAL_VENT_ACH, "default"))
        results[f"{model}/supply_air"] = by_file(run(with_supply, model, NATURAL_VENT_ACH, "supply_air"))
    return results


def fitted_runs(stretches: list[pd.DataFrame]) -> dict[str, dict]:
    """Infiltration fitted on the fit file (default background), tested on the other two files."""
    fit_set = [s for s in stretches if s["file"].iloc[0] == FIT_FILE]
    test_set = [s for s in stretches if s["file"].iloc[0] != FIT_FILE]
    results = {}
    for model in UPDATES:
        fit = minimize_scalar(lambda ach: pool(run(fit_set, model, ach, "default"))["rmse_all"],
                              bounds=FIT_BOUNDS_H, method="bounded")
        results[model] = {"natural_ach": float(fit.x), "rmse_all_fit_file": float(fit.fun),
                          "test": by_file(run(test_set, model, float(fit.x), "default"))}
    return results


def exploratory(stretches: list[pd.DataFrame]) -> dict[str, object]:
    """Added after the first result, exploratory: where the corrected update's error comes from.

    Per-stretch spread, a lag of the measurement behind the simulation, the error of 10-min means
    (the benchmark's control interval), and one factor on the measured airflow fitted on the fit file.
    """
    per_stretch, lag_sums, ten_min = [], {lag: [0.0, 0] for lag in range(LAGS_MIN + 1)}, []
    for s in stretches:
        measured, occupied = s["co2"].to_numpy(), s["people"].to_numpy() > 0
        error = simulate(s, corrected_update, NATURAL_VENT_ACH, backgrounds(s, "default")) - measured
        if occupied.any():
            per_stretch.append(math.sqrt(np.mean(error[occupied] ** 2)))
        for lag, sums in lag_sums.items():
            end = len(error) - lag
            lagged, mask = error[:end] + measured[:end] - measured[lag:], occupied[:end]
            sums[0] += float(np.sum(lagged[mask] ** 2))
            sums[1] += int(mask.sum())
        blocks = len(s) // BLOCK_MIN
        means = error[:blocks * BLOCK_MIN].reshape(blocks, BLOCK_MIN).mean(axis=1)
        ten_min.append(means[occupied[:blocks * BLOCK_MIN].reshape(blocks, BLOCK_MIN).any(axis=1)])
    ten_min_errors = np.concatenate(ten_min)

    def scaled(factor: float, keep: Callable[[str], bool]) -> list[pd.DataFrame]:
        return [s.assign(mechanical_ach=s["mechanical_ach"] * factor) for s in stretches if keep(s["file"].iloc[0])]

    fit = minimize_scalar(lambda f: pool(run(scaled(f, lambda n: n == FIT_FILE), "corrected", NATURAL_VENT_ACH,
                                             "default"))["rmse_all"], bounds=EFFECTIVENESS_BOUNDS, method="bounded")
    test = pool(run(scaled(float(fit.x), lambda n: n != FIT_FILE), "corrected", NATURAL_VENT_ACH, "default"))
    return {"per_stretch_rmse_occupied_quartiles": np.percentile(per_stretch, [25, 50, 75]).tolist(),
            "rmse_occupied_by_lag_min": {lag: math.sqrt(a / n) for lag, (a, n) in lag_sums.items()},
            "ten_min_means": {"rmse": float(np.sqrt(np.mean(ten_min_errors ** 2))),
                              "bias": float(ten_min_errors.mean()), "blocks": len(ten_min_errors)},
            "airflow_factor": {"fitted": float(fit.x), "test": test}}


def reading(primary: dict[str, float]) -> dict[str, float | bool]:
    """The rule fixed before the run, applied to the corrected update's pooled primary result."""
    bias_share = primary["bias_occupied"] / primary["mean_excess_occupied"]
    return {"rmse_occupied": primary["rmse_occupied"], "bias_share_of_excess": bias_share,
            "agrees": primary["rmse_occupied"] <= AGREE_RMSE_PPM and abs(bias_share) <= AGREE_BIAS_SHARE}


def main() -> None:
    """Run the validation, log the tables and write them to ``results/validation_aalto/``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    stretches = load_stretches()
    fixed = fixed_runs(stretches)
    fitted = fitted_runs(stretches)
    verdict = reading(fixed["corrected/default"]["pooled"])
    LOG.info("Room %.2f m3, %d stretches, %d minutes\n", VOLUME_M3, len(stretches), sum(map(len, stretches)))
    for case, files in fixed.items():
        table = pd.DataFrame(files).T.round(1)
        LOG.info("%s, infiltration %.2f 1/h [ppm]:\n%s\n", case, NATURAL_VENT_ACH, table.to_string())
    for model, result in fitted.items():
        LOG.info("%s, infiltration fitted on %s: %.3f 1/h (RMSE there %.1f ppm); test [ppm]:\n%s\n", model,
                 FIT_FILE, result["natural_ach"], result["rmse_all_fit_file"],
                 pd.DataFrame(result["test"]).T.round(1).to_string())
    LOG.info("Reading (fixed before the run): %s\n", verdict)
    explored = exploratory(stretches)
    LOG.info("Exploratory (added after the first result): %s", json.dumps(explored, indent=1))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps({
        "room_m3": VOLUME_M3, "natural_ach": NATURAL_VENT_ACH, "stretches": len(stretches),
        "fixed": fixed, "fitted": fitted, "reading": verdict, "exploratory": explored}, indent=1))


if __name__ == "__main__":
    main()
