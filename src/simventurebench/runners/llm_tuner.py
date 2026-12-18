"""Multi-room PID control with daily LLM gain tuning.

Each room runs a standard PID controller during the day (zero LLM latency).
At the end of each day the LLM reviews per-room KPIs and adjusts the PID
PI parameters -- |Kp| and the integral time constant tau_i -- for the next
day.

Convergence per room:
  - A room is considered converged when its rolling breach count over the last
    CONVERGENCE_WINDOW days is at most MAX_BREACHES_IN_WINDOW.  This tolerates
    isolated occupancy-spike days without resetting an otherwise stable room.
  - Converged rooms skip the LLM call to save cost, but are re-evaluated every
    RECHECK_INTERVAL days as a safety net.
  - Convergence resets only when breaches in the rolling window exceed the
    tolerance threshold.

Output artefacts (saved to OUTPUT_DIR):
  - llm_tuner_co2.csv / _actions.csv / _people.csv   (ExperimentLogger)
  - param_history.csv   (per-room, per-day |Kp| + tau_i + KPIs + converged)
  - tuning_log.jsonl    (one JSON record per LLM call: prompt, response, cost)

Run from the repo root (``--help`` lists the flags; an existing run is never
overwritten unless ``--overwrite`` is passed):
    python -m simventurebench.runners.llm_tuner --output-dir results/<new run>
"""
from __future__ import annotations

from simventurebench import paths
from simventurebench.arms import ARMS
import argparse
import csv
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from tqdm import tqdm


from dotenv import load_dotenv

load_dotenv(paths.ENV_FILE)

from simventurebench.analysis.tracker import log_experiment
from simventurebench.analysis.kpi import ROOM_VOLUMES, compute_daily_kpis
from simventurebench.llm.pid_tuner import (
    NYQUIST_TAU_I_MIN,
    TUNER_PROMPT_VERSION,
    PIDTuner,
    RULE_VARIANTS,
    RandomProposer,
    RuleProposer,
    _SEED_KP_MAGNITUDE,
    _SEED_TAU_I_MIN,
    gains_to_pid_terms,
)
from simventurebench.analysis.logger import ExperimentLogger, add_overwrite_flag, refuse_overwrite
from simventurebench.protocol.seeds import isolate_global_rng
from simventurebench.analysis.pairing import assert_paired
from simventurebench.llm.providers import PROVIDERS, model_suffix, provider_tag, require_server, resolve_model_id
from simventurebench.protocol.config import (
    CONFIG, N_DAYS, ROOMS, TIMESTEP,
    PROVIDER as _SHARED_PROVIDER, MODEL as _SHARED_MODEL,
)
from simventurebench.controllers.pid_controller import PIDController
from simventurebench.protocol.seeds import SEED_LIST_ID, SEED_LIST_SUFFIX, seed_day
from simventurebench.protocol.sensor_noise import NIGHTLY_NOISE_SEED, NoisySensor
from simventurebench.sim.simulator import BuildingSimulator
from simventurebench.protocol.ventilation import CO2_OPERATING_TARGET, CO2_SCORING_LIMIT

# ── Simulation parameters ─────────────────────────────────────────────────────
# ROOMS / N_DAYS / TIMESTEP come from src/simventurebench/protocol/config.py so this arm
# shares the protocol with every other multi_shared runner. Edit them there.
# ── Output ────────────────────────────────────────────────────────────────────
def default_output_dir(provider: str, model: str) -> str:
    """The run of record's folder; a run on another provider or model gets one of its own."""
    return str(paths.RESULTS / (ARMS["llm_tuner"].folder + model_suffix(provider, model) + SEED_LIST_SUFFIX))


OUTPUT_DIR    = default_output_dir(_SHARED_PROVIDER, _SHARED_MODEL)   # the run of record (step limit)
OUTPUT_PREFIX = "llm_tuner_"
# Shared production history. Smoke tests and probes pass --no-tracker.
TRACKER_PATH  = str(paths.TRACKER)
# ── LLM provider ──────────────────────────────────────────────────────────────
# Follows simventurebench.protocol.config so this arm switches with every other one.
# Pass --provider and --model to run another model.
PROVIDER    = _SHARED_PROVIDER
MODEL       = _SHARED_MODEL
TEMPERATURE = 0.0
# ── Convergence parameters ────────────────────────────────────────────────────
CONVERGENCE_WINDOW     = 7   # rolling window size for breach tracking
MAX_BREACHES_IN_WINDOW = 1   # tolerated breaches per window (0 = strict)
RECHECK_INTERVAL       = 10  # force re-evaluation of converged rooms every N days
HISTORY_DEPTH          = 5   # days of history sent to the LLM in the prompt
# ─────────────────────────────────────────────────────────────────────────────


# ── Per-room state ─────────────────────────────────────────────────────────────

def _initial_gains() -> dict[str, float]:
    """Day-0 parameters: the SIMC-derived baseline.

    The search *starts* where the classical baseline sits, so LLM-Tuner measures whether
    the tuner can improve on a principled controller rather than whether it can
    escape an arbitrary one -- which is what the old 1.0/1.0/1.0 scale origin
    measured once the SIMC gains replaced the 0.175 defaults.
    """
    return {"kp_magnitude": _SEED_KP_MAGNITUDE, "tau_i_min": _SEED_TAU_I_MIN}


def _apply_gains_to_pid(pid: PIDController, gains: dict[str, float]) -> None:
    """Write the tuner's ``(|Kp|, tau_i)`` onto a PIDController in-place."""
    pid.kp, pid.ki, pid.kd = gains_to_pid_terms(gains)


def _is_kpis_good(kpis: dict) -> bool:
    """Return True when today's KPIs meet the no-breach criteria."""
    return (
        kpis.get("max_co2_ppm", 9999) < CO2_SCORING_LIMIT
        and kpis.get("pct_time_above_limit", 1.0) == 0.0
    )


def _detect_oscillation(history: list[dict], window: int = 4) -> bool:
    """Return True when |Kp| has been alternating up/down for >= 2 consecutive pairs.

    Requires at least 3 history entries and checks the last `window` values.
    A strict alternating pattern (each change reverses the previous) signals a
    limit cycle where the LLM trims on good days and recovers after breaches.
    """
    recent = history[-window:]
    if len(recent) < 3:
        return False
    kp_values = [h["gains"]["kp_magnitude"] for h in recent]
    changes = [kp_values[i + 1] - kp_values[i] for i in range(len(kp_values) - 1)]
    return all(changes[i] * changes[i + 1] < 0 for i in range(len(changes) - 1))


# ── Per-day helpers ────────────────────────────────────────────────────────────

def _run_one_day(
    sim: BuildingSimulator,
    pids: dict[int, PIDController],
    logger: ExperimentLogger,
    sensor: NoisySensor,
) -> None:
    """Execute one simulated day, recording all steps; the PIDs read the sensor, the log the truth."""
    while not sim.day_complete:
        if sim.in_working_hours:
            obs = sensor.read(sim.co2)
            vent = {r: pids[r](obs[r], dt=TIMESTEP) for r in ROOMS}
        else:
            vent = {r: 0.0 for r in ROOMS}
        sim.step(vent)
        logger.record(sim.day, sim.time_of_day, sim.co2, vent, sim.people)


def _compute_room_kpis(logger: ExperimentLogger, day: int, sensor: NoisySensor) -> dict[int, dict]:
    """Working-hours KPIs for every room on a given day, from the readings the tuner is shown.

    The sensor's draws are taken per room in room order, so they do not depend on
    anything but the day; with ``sigma_ppm == 0`` the true readings are used.
    """
    room_kpis = {}
    for r in ROOMS:
        co2_wh, ach_wh, _ = logger.working_hours_arrays(r, day)
        seen = sensor.read(dict(enumerate(co2_wh)))
        room_kpis[r] = compute_daily_kpis(
            np.fromiter(seen.values(), float, len(seen)), ach_wh, TIMESTEP, ROOM_VOLUMES[r]
        )
    return room_kpis


# ── Output helpers ─────────────────────────────────────────────────────────────

def _save_param_history(
    param_history: dict[int, list[dict]],
    output_dir: str,
) -> None:
    """Write per-room, per-day parameter + KPI history to CSV."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    rows = []
    for room, entries in param_history.items():
        for e in entries:
            rows.append({
                "room":               room,
                "day":                e["day"],
                "kp_magnitude":       e["gains"]["kp_magnitude"],
                "tau_i_min":          e["gains"]["tau_i_min"],
                "sub_nyquist":        e["gains"]["tau_i_min"] < NYQUIST_TAU_I_MIN,
                "max_co2_ppm":        e["max_co2_ppm"],
                "mean_co2_ppm":       e["mean_co2_ppm"],
                "pct_time_above_limit": e["pct_time_above_limit"],
                "vent_ach_h":         e["vent_ach_h"],
                "exceedance_ppm_min": e["exceedance_ppm_min"],
                "converged":          e["converged"],
                "llm_called":         e["llm_called"],
            })
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    csv_path = path / "param_history.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Param history  → {csv_path}")


def _save_tuning_log(
    tuning_records: list[dict],
    output_dir: str,
) -> None:
    """Write one JSONL entry per LLM call."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    jsonl_path = path / "tuning_log.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for record in tuning_records:
            f.write(json.dumps(record) + "\n")
    print(f"  Tuning log     → {jsonl_path}")


# ── Main experiment ────────────────────────────────────────────────────────────

def make_tuner(provider: str, model: str, random_proposals: int | None = None,
               rule_proposals: str | None = None) -> PIDTuner | RandomProposer | RuleProposer:
    """The nightly proposer: the LLM tuner, or one of the two no-LLM controls.

    Args:
        provider: The LLM provider.
        model: A logical model name or any id the provider serves.
        random_proposals: Seed of :class:`RandomProposer`, which replaces the LLM.
        rule_proposals: Variant of :class:`RuleProposer`, which replaces the LLM.
    """
    if random_proposals is not None and rule_proposals is not None:
        raise ValueError("choose one no-LLM control: random proposals or coded rules, not both")
    if rule_proposals is not None:
        return RuleProposer(variant=rule_proposals)
    if random_proposals is not None:
        return RandomProposer(seed=random_proposals)
    return PIDTuner(provider=provider, model_id=resolve_model_id(provider, model), temperature=TEMPERATURE)


def run_experiment(
    n_days: int = N_DAYS,
    output_dir: str = OUTPUT_DIR,
    tracker_path: str | None = TRACKER_PATH,
    sensor_sigma: float = 0.0,
    random_proposals: int | None = None,
    rule_proposals: str | None = None,
    provider: str = PROVIDER,
    model: str = MODEL,
) -> None:
    """Run the tuner arm and save its artefacts.

    Args:
        n_days: Simulated days.
        output_dir: Results directory, repo-relative.
        tracker_path: Tracker CSV to append the run to; ``None`` skips the row.
        sensor_sigma: CO2 sensor noise [ppm] on what the PID reads at every step and
            on the day's readings the tuner is shown at night; the
            plant and the scored log stay on the true concentration.
        random_proposals: Seed of :class:`RandomProposer`, which replaces the LLM
            (the no-LLM control); ``None`` runs the LLM tuner.
        rule_proposals: Variant of :class:`RuleProposer`, the prompt's tuning rules
            coded, which replaces the LLM (the second no-LLM control).
        provider: The LLM provider; the default is the run of record's.
        model: A logical model name or any id the provider serves; the default is the
            run of record's.
    """
    t0 = time.perf_counter()

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    sim    = BuildingSimulator(config=CONFIG, rooms=ROOMS, timestep=TIMESTEP)
    logger = ExperimentLogger(rooms=ROOMS, n_days=n_days, timestep=TIMESTEP)
    tuner = make_tuner(provider, model, random_proposals, rule_proposals)
    no_llm_tag = (f"llm_tuner_rules_as_code_{rule_proposals}" if rule_proposals is not None else
                  f"llm_tuner_random_proposals_seed{random_proposals}" if random_proposals is not None else None)

    # Per-room state initialisation
    gains:            dict[int, dict[str, float]]        = {r: _initial_gains() for r in ROOMS}
    param_history:    dict[int, list[dict]]              = {r: [] for r in ROOMS}
    breach_window:    dict[int, deque[bool]]             = {
        r: deque(maxlen=CONVERGENCE_WINDOW) for r in ROOMS
    }
    converged_on_day: dict[int, int | None]              = {r: None for r in ROOMS}
    tuning_records:   list[dict]                         = []

    pids = {r: PIDController(setpoint=CO2_OPERATING_TARGET) for r in ROOMS}
    sensor = NoisySensor(sigma_ppm=sensor_sigma)
    nightly_sensor = NoisySensor(sigma_ppm=sensor_sigma, seed=NIGHTLY_NOISE_SEED)

    seed_day(0)
    sim.reset()

    for day in tqdm(range(n_days), desc="LLM-PID tuner"):
        # Apply current gains before starting the day
        for r in ROOMS:
            _apply_gains_to_pid(pids[r], gains[r])
            pids[r].reset()

        _run_one_day(sim, pids, logger, sensor)
        if day + 1 < n_days:
            seed_day(day + 1)
            sim.next_day()

        # ── End-of-day: compute KPIs ─────────────────────────────────────────
        room_kpis = _compute_room_kpis(logger, day, nightly_sensor)

        print(f"\nDay {day:3d}  ── per-room KPI summary ──")
        for r in ROOMS:
            k = room_kpis[r]
            tag = "[BREACH]" if k["max_co2_ppm"] >= CO2_SCORING_LIMIT else "[ok]   "
            breaches_in_window = sum(breach_window[r])
            cnv = "converged" if converged_on_day[r] is not None else f"breaches={breaches_in_window}/{len(breach_window[r])}"
            print(
                f"  R{r:2d} {tag}  "
                f"max={k['max_co2_ppm']:6.1f} ppm  "
                f"vent={k['vent_ach_h']:.3f} ACH·h  "
                f"|Kp|={gains[r]['kp_magnitude']:.5f} tau_i={gains[r]['tau_i_min']:5.1f}m  "
                f"{cnv}"
            )

        # ── End-of-day: LLM tuning per room ──────────────────────────────────
        for r in ROOMS:
            kpis = room_kpis[r]
            kpi_degraded = kpis["max_co2_ppm"] >= CO2_SCORING_LIMIT

            # Update rolling breach window before convergence check
            breach_window[r].append(kpi_degraded)
            window_full    = len(breach_window[r]) == CONVERGENCE_WINDOW
            breaches_in_wn = sum(breach_window[r])
            window_ok      = window_full and breaches_in_wn <= MAX_BREACHES_IN_WINDOW

            already_converged = converged_on_day[r] is not None

            # Reset convergence when the window becomes too breach-heavy
            if already_converged and not window_ok and window_full:
                breach_window[r].clear()
                converged_on_day[r] = None
                print(
                    f"  R{r}: convergence reset "
                    f"({breaches_in_wn} breaches in last {CONVERGENCE_WINDOW} days)"
                )
                already_converged = False

            # Mark convergence when window fills cleanly
            if window_ok and converged_on_day[r] is None:
                converged_on_day[r] = day
                print(
                    f"  R{r}: CONVERGED on day {day} "
                    f"({breaches_in_wn}/{CONVERGENCE_WINDOW} breaches in window)"
                )

            # Decide whether to call the LLM
            periodic_recheck = (
                already_converged and (day - converged_on_day[r]) % RECHECK_INTERVAL == 0
            )
            should_tune = not already_converged or kpi_degraded or periodic_recheck

            if should_tune:
                hist = param_history[r][-HISTORY_DEPTH:]
                oscillating = _detect_oscillation(param_history[r])
                oscillation_hint = (
                    "OSCILLATION DETECTED: |Kp| has been alternating up and down "
                    "over recent days. Apply Rule 5: output the SAME values as today — "
                    "do NOT change either parameter."
                ) if oscillating else ""

                with isolate_global_rng():  # a retried call must not shift tomorrow's occupancy
                    outcome = tuner.tune_room(
                        room=r,
                        day=day,
                        day_kpis=kpis,
                        current_gains=gains[r],
                        history=list(reversed(hist)),  # most recent first
                        oscillation_hint=oscillation_hint,
                    )

                tuning_records.append({
                    "room":         r,
                    "day":          day,
                    "prompt_user":  outcome.prompt_user,
                    "raw_response": outcome.raw_response,
                    "new_gains":    outcome.gains,
                    "reasoning":    outcome.reasoning,
                    "tokens":       outcome.tokens,
                    "cost_usd":     outcome.cost_usd,
                    "latency_s":    outcome.latency_s,
                    "success":      outcome.success,
                    "oscillating":  oscillating,
                })

                if outcome.success:
                    gains[r] = outcome.gains
                    osc_tag = " [OSC]" if oscillating else ""
                    print(
                        f"  R{r}: tuned{osc_tag} → "
                        f"|Kp|={outcome.gains['kp_magnitude']:.5f}  "
                        f"tau_i={outcome.gains['tau_i_min']:.1f} min  "
                        f"(${outcome.cost_usd:.4f}, {outcome.latency_s:.1f}s)  "
                        f'"{outcome.reasoning[:80]}"'
                    )
                else:
                    print(f"  R{r}: LLM call failed — keeping previous gains. {outcome.reasoning}")
            else:
                print(f"  R{r}: skipped (converged day {converged_on_day[r]})")

            # ── Record param history entry ───────────────────────────────────
            param_history[r].append({
                "day":                  day,
                "gains":                gains[r].copy(),
                "max_co2_ppm":          kpis["max_co2_ppm"],
                "mean_co2_ppm":         kpis["mean_co2_ppm"],
                "pct_time_above_limit": kpis["pct_time_above_limit"],
                "vent_ach_h":           kpis["vent_ach_h"],
                "exceedance_ppm_min":   kpis["exceedance_ppm_min"],
                "converged":            converged_on_day[r] is not None,
                "llm_called":           should_tune,
            })

    # ── Save results ──────────────────────────────────────────────────────────
    elapsed_s = time.perf_counter() - t0

    logger.save(output_dir, prefix=OUTPUT_PREFIX)
    print(f"\nSaved CSVs to {output_dir}/")
    logger.print_summary()

    _save_param_history(param_history, output_dir)
    _save_tuning_log(tuning_records, output_dir)
    tuner.print_cost_summary()

    # Convergence report
    print("\n── Convergence summary ──")
    for r in ROOMS:
        if converged_on_day[r] is not None:
            final = param_history[r][-1]["gains"]
            print(
                f"  R{r:2d}: converged day {converged_on_day[r]:3d}  "
                f"final |Kp|={final['kp_magnitude']:.5f} tau_i={final['tau_i_min']:.1f} min"
                f"{'  [SUB-NYQUIST]' if final['tau_i_min'] < NYQUIST_TAU_I_MIN else ''}"
            )
        else:
            print(f"  R{r:2d}: not converged within {n_days} days")

    log_experiment(
        controller=(no_llm_tag or "llm_tuner") + (f"_noise{sensor_sigma:g}" if sensor_sigma else ""),
        rooms=ROOMS,
        n_days=n_days,
        timestep=TIMESTEP,
        config=CONFIG,
        seed_list=SEED_LIST_ID,
        logger=logger,
        elapsed_s=elapsed_s,
        output_dir=output_dir,
        model_id=provider_tag(provider, tuner.model_id) if no_llm_tag is None else f"none ({tuner.model_id})",
        tracker_path=tracker_path,
        temperature=TEMPERATURE,
        prompt_version=f"tuner-{TUNER_PROMPT_VERSION}",
        # Rooms are tuned one after another, never concurrently.
        max_workers=1,
    )
    assert_paired(output_dir, OUTPUT_PREFIX)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--days", type=int, default=N_DAYS,
                        help=f"simulated days (default {N_DAYS})")
    parser.add_argument("--output-dir", default=None,
                        help=f"results directory (default {OUTPUT_DIR}, suffixed for another provider or model)")
    parser.add_argument("--no-tracker", action="store_true",
                        help="skip the tracker row (use for smoke tests and probes)")
    parser.add_argument("--sensor-sigma", type=float, default=0.0,
                        help="CO2 sensor noise [ppm] on the PID's readings and the nightly summary")
    parser.add_argument("--random-proposals", type=int, default=None, metavar="SEED",
                        help="no-LLM control: random steps within the step limit replace the LLM's proposals")
    parser.add_argument("--rule-proposals", choices=sorted(RULE_VARIANTS), default=None, metavar="VARIANT",
                        help="no-LLM control: the prompt's tuning rules, coded, replace the LLM's proposals "
                             f"({', '.join(sorted(RULE_VARIANTS))})")
    parser.add_argument("--provider", default=PROVIDER, choices=PROVIDERS,
                        help=f"the tuner's LLM provider (default {PROVIDER})")
    parser.add_argument("--model", default=MODEL,
                        help=f"logical model name or any id the provider serves (default {MODEL})")
    add_overwrite_flag(parser)
    args = parser.parse_args(argv)
    no_llm = args.random_proposals is not None or args.rule_proposals is not None
    if no_llm and (args.provider, args.model) != (PROVIDER, MODEL):
        parser.error("--provider and --model choose the LLM; the no-LLM controls call none")
    return args


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    output_dir = args.output_dir or default_output_dir(args.provider, args.model)
    refuse_overwrite(output_dir, OUTPUT_PREFIX, args.overwrite)
    if args.random_proposals is None and args.rule_proposals is None:  # both replace the LLM
        require_server(args.provider)
    run_experiment(
        n_days=args.days,
        output_dir=output_dir,
        tracker_path=None if args.no_tracker else TRACKER_PATH,
        sensor_sigma=args.sensor_sigma,
        random_proposals=args.random_proposals,
        rule_proposals=args.rule_proposals,
        provider=args.provider,
        model=args.model,
    )


if __name__ == "__main__":
    main()
