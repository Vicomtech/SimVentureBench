"""Simulate the SIMC-derived PID point and test it against the PID gain grid's front.

The gains come from :func:`simventurebench.controllers.pid_controller.simc_pi_gains` (zero fitted
parameters). The falsification rule was fixed before the first run: the derivation
is **rejected** if any PID grid config Pareto-dominates it on (%time > limit,
ACH.h). Uses the grid's protocol unchanged (:mod:`simventurebench.runners.pid_grid`: 14 simulated rooms,
eval rooms [1, 6, 9, 14], 100 seeded days, 10-min control).

On the fixed plant (2026-09-16) the rule fired and the SIMC gains were kept by
an author's decision. That decision is recorded in ``derived.json`` under ``deviation`` and
is **preserved** when this script re-validates: it is an author's decision, not a
computed field, so regenerating the numbers must never silently erase it.

Run from the repo root, after ``python -m simventurebench.runners.pid_grid``::

    python -m simventurebench.runners.pid_simc --run --validate
"""
from __future__ import annotations

from simventurebench import paths
import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd


from simventurebench.runners import pid_grid as tune_pid
from simventurebench.controllers.pid_controller import PIDController, simc_pi_gains
from simventurebench.protocol.ventilation import CO2_OPERATING_TARGET, CO2_OUTDOOR_PPM, CO2_SCORING_LIMIT

RESULTS_DIR = (paths.RESULTS / "pid_derived_gains")
RECORD = RESULTS_DIR / "derived.json"
AXES = ("pct_time_above_limit", "vent_ach_h")
REPORTED = AXES + ("max_co2_ppm", "exceedance_ppm_min")
GRID_KEYS = ("kd_mode", "tau_i_min", "kp_magnitude")


def simc_grid_key() -> tuple[float, float, str]:
    """The SIMC point in :mod:`simventurebench.runners.pid_grid`'s (tau_i, |k_p|, kd_mode) key form."""
    kp, ki, kd = simc_pi_gains()
    default = PIDController()
    if (default.kp, default.ki, default.kd) != (kp, ki, kd):
        raise RuntimeError("PIDController() defaults are not the SIMC gains; the headline arm drifted")
    if kd != 0.0 or tune_pid.TAU_D_MIN["kd_zero"] != 0.0:
        raise RuntimeError("SIMC prescribes PI; kd must be zero")
    return kp / ki, -kp, "kd_zero"


def code_version() -> str:
    """``git describe`` of the working tree -- which plant and gains produced the record."""
    described = subprocess.run(["git", "describe", "--tags", "--always", "--dirty"],
                               capture_output=True, text=True, cwd=Path(__file__).resolve().parent)
    return described.stdout.strip() or "unknown (not a git checkout)"


def dominators(front: pd.DataFrame, point: pd.Series) -> pd.DataFrame:
    """Grid configs no worse on both axes and strictly better on one."""
    a, b = AXES
    no_worse = (front[a] <= point[a]) & (front[b] <= point[b])
    better = (front[a] < point[a]) | (front[b] < point[b])
    return front[no_worse & better]


def project_relative(path: Path) -> str:
    """``path`` relative to the project directory, so the record names no folder of the machine
    (it is deposited); as given when it lies outside the project."""
    try:
        return str(Path(path).resolve().relative_to(paths.ROOT))
    except ValueError:
        return str(path)


def build_record(point: pd.Series, front: pd.DataFrame, run_dir: Path) -> dict:
    """The derived.json content: inputs, gains, protocol, result and the rule's verdict."""
    kp, ki, kd = simc_pi_gains()
    dom = dominators(front, point)
    lower = front[front[AXES[0]] < point[AXES[0]]]
    knee = json.loads((tune_pid.RESULTS_DIR / "knee.json").read_text())
    validation = {
        "rule": f"REJECT if any D0 grid config Pareto-dominates on (%>{CO2_SCORING_LIMIT:.0f}, ACH.h)",
        "dominators": int(len(dom)),
        "of_configs": int(len(front)),
        "verdict": "STANDS" if dom.empty else "REJECTED",
        "on_pareto_front": bool(dom.empty),
        "lower_pct_configs": int(len(lower)),
        "cheapest_lower_pct_ach_h": float(lower[AXES[1]].min()) if len(lower) else None,
        "dominator_configs": [{k: row[k] for k in GRID_KEYS + REPORTED} for _, row in dom.iterrows()],
        "locked_fallback_knee": {k: knee[k] for k in GRID_KEYS + REPORTED},
    }
    return {
        "item": "D0'",
        "generated": date.today().isoformat(),
        "code_version": code_version(),
        "method": "SIMC PI (Skogestad 2003; Skogestad & Grimholt 2012 ch.5), half rule eq. (5.12)",
        "refs": ["10.1016/S0959-1524(02)00062-8", "10.1007/978-1-4471-2425-2_5"],
        "inputs": {"setpoint_ppm": CO2_OPERATING_TARGET, "co2_outdoor_ppm": CO2_OUTDOOR_PPM,
                   "delta_c_ppm": CO2_OPERATING_TARGET - CO2_OUTDOOR_PPM,
                   "control_interval_min": float(tune_pid.TIMESTEP),
                   "theta_min": tune_pid.TIMESTEP / 2, "tau_c_min": tune_pid.TIMESTEP / 2},
        "formulas": {"kp": "-1/(delta_c * h_hours)", "tau_i_min": "min(tau_1, 4*h) -> cap binds",
                     "kd": "0 (first-order model => PI)"},
        "gains": {"kp": kp, "ki": ki, "kd": kd, "tau_i_min": kp / ki, "dead_band_ppm": 0.0},
        "fitted_parameters": 0,
        "protocol": {"days": tune_pid.N_DAYS, "rooms_simulated": tune_pid.ROOMS,
                     "eval_rooms": tune_pid.EVAL_ROOMS, "timestep_min": tune_pid.TIMESTEP,
                     "seeded": f"src/simventurebench/protocol/seeds.py {tune_pid.SEED_LIST_ID}",
                     "scoring_limit_ppm": CO2_SCORING_LIMIT},
        "result": {k: float(point[k]) for k in REPORTED},
        "validation": validation,
        "run_dir": project_relative(run_dir),
    }


def main() -> None:
    """Simulate and/or validate the SIMC point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="store_true", help="simulate the SIMC point (~30 s)")
    ap.add_argument("--validate", action="store_true", help="score it and apply the rule; writes derived.json")
    args = ap.parse_args()
    if not (args.run or args.validate):
        ap.error("pass --run and/or --validate")

    key = simc_grid_key()
    run_dir = RESULTS_DIR / tune_pid.config_tag(*key)
    if args.run:
        run_dir = tune_pid.run_single_config(*key, out_root=RESULTS_DIR)
    if not args.validate:
        return

    point = tune_pid.score({key: run_dir}).iloc[0]
    front = pd.read_csv(tune_pid.RESULTS_DIR / "front.csv")
    record = build_record(point, front, run_dir)
    if RECORD.exists():
        previous = json.loads(RECORD.read_text())
        if "deviation" in previous:
            record["deviation"] = previous["deviation"]
    RECORD.write_text(json.dumps(record, indent=2, default=float))

    print(json.dumps(record["result"], indent=2))
    print(json.dumps({k: v for k, v in record["validation"].items() if k != "locked_fallback_knee"}, indent=2))
    if "deviation" in record:
        print(f"  deviation on record (kept): {record['deviation']['action']}")


if __name__ == "__main__":
    main()
