"""Experiment tracker for archABM control runs.

Logs one experiment per row to a flat CSV with controller metadata, parameters,
KPIs, and optional LLM token usage.

Usage::

    from simventurebench.analysis.tracker import log_experiment
    import time

    t0 = time.perf_counter()
    # ... run experiment (simulator, logger, llm_log) ...
    log_experiment(
        controller="llm_basic",
        rooms=[ROOM],
        n_days=N_DAYS,
        timestep=TIMESTEP,
        config=CONFIG,
        logger=logger,
        elapsed_s=time.perf_counter() - t0,
        output_dir=OUTPUT_DIR,
        model_id=MODEL_ID,
        temperature=TEMPERATURE,
        think=THINK,
        llm_log=llm_log,
    )
"""
from __future__ import annotations

from simventurebench import paths
import csv
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from simventurebench.analysis.kpi import compute_kpis, aggregate_kpis
from simventurebench.analysis.logger import ExperimentLogger


#: Column order of the tracker CSV. Appending a name here is a schema change:
#: :func:`_migrate_header` rewrites any existing CSV to match, so old rows gain
#: the new column empty rather than silently mis-aligning under the old header.
_FIELDNAMES: list[str] = [
    "timestamp",
    "controller",
    "rooms",
    "n_days",
    "timestep_min",
    "config",
    "seed_list",
    "max_workers",
    "model_id",
    "temperature",
    "think",
    "prompt_version",
    "served_upstream",
    "mean_co2_ppm",
    "max_co2_ppm",
    "exceedance_ppm_min",
    "pct_time_above_limit",
    "vent_ach_h",
    "air_vol_m3",
    "vent_efficiency",
    "llm_calls",
    "llm_failures",
    "llm_failure_rate_pct",
    "tokens_input",
    "tokens_output",
    "tokens_total",
    "elapsed_s",
    "output_dir",
]


def _migrate_header(tracker_path: Path) -> None:
    """Rewrite an existing tracker CSV whose header differs from :data:`_FIELDNAMES`.

    ``csv.DictWriter`` writes values positionally against the fieldnames it was
    given, so appending a row with a new column set to a file carrying the old
    header silently shifts every value in that row. This reads the old rows,
    backs the file up, and rewrites it under the current header with missing
    columns left blank.

    Args:
        tracker_path: Path to the tracker CSV. A no-op if it does not exist or
            already matches.
    """
    if not tracker_path.exists():
        return
    with tracker_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames == _FIELDNAMES:
            return
        rows = list(reader)

    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    backup = tracker_path.with_name(f"{tracker_path.stem}.{stamp}.bak.csv")
    shutil.copy2(tracker_path, backup)

    with tracker_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in _FIELDNAMES})

    print(f"  Tracker schema migrated ({len(rows)} rows); backup → {backup}")


def log_experiment(
    *,
    controller: str,
    rooms: int | list[int],
    n_days: int,
    timestep: int,
    config: str | None,
    logger: ExperimentLogger,
    seed_list: str | None = None,
    max_workers: int | None = None,
    elapsed_s: float,
    output_dir: str,
    model_id: str | None = None,
    temperature: float | None = None,
    think: bool | None = None,
    prompt_version: str | None = None,
    served_upstream: str | None = None,
    llm_log: Any = None,
    tracker_path: str | Path | None = str(paths.TRACKER),
) -> None:
    """Log one experiment run to the tracker CSV.

    Appends a single row with experiment metadata, KPIs, and optional LLM stats.
    Creates the CSV with header on first call.

    Args:
        controller:    Controller name (e.g., "pid", "llm_basic", "llm_step").
        rooms:         Room ID(s) — int or list of ints.
        n_days:        Number of simulated days.
        timestep:      Simulation timestep in minutes.
        config:        Config filename (or None for default).
        max_workers:   Concurrent per-room LLM calls used by this run. RESULT-
            AFFECTING, not just a speed knob: measured 2026-08-23, serial and
            4-worker runs are each perfectly reproducible (109/109) but disagree
            with each other on 0.9 % of calls -- llama.cpp selects different
            kernels for a different batch dimension, and near-threshold logits
            flip. Over a 100-day run divergence is certain, so two runs are
            comparable only at the same worker count.
        seed_list:     Identifier of the occupancy seed list used
                       (:data:`simventurebench.protocol.seeds.SEED_LIST_ID`); None for unseeded runs.
        logger:        ExperimentLogger instance with completed run data.
        elapsed_s:     Total wall-clock time for the run in seconds.
        output_dir:    Output directory where results were saved.
        model_id:      LLM model ID (if applicable); None for non-LLM runs.
        temperature:   LLM temperature (if applicable).
        think:         LLM thinking mode flag (if applicable).
        prompt_version: Prompt version string (e.g. "v3"); None for non-LLM runs.
        served_upstream: For hosted runs, the upstream provider OpenRouter actually
                       served the calls from. Routing is pinned (simventurebench.llm.providers)
                       but the served artifact must still be recorded.
        llm_log:       LLMInteractionLogger instance (if applicable); None otherwise.
        tracker_path:  Path to tracker CSV file (default: results/experiment_tracker.csv).
            Pass None to skip the row entirely -- use this for smoke tests and
            probes. The default is the SHARED PRODUCTION HISTORY: a stray 2-day
            run lands beside the 100-day runs of record and has to be found and
            removed by hand afterwards.
    """
    tracker_path = None if tracker_path is None else Path(tracker_path)

    # Normalise rooms to list
    rooms_list = [rooms] if isinstance(rooms, int) else list(rooms)
    rooms_str = ",".join(map(str, rooms_list))

    # Compute KPIs (aggregate across rooms and days)
    run_dict = {"_": (logger.co2, logger.actions, logger.people)}
    try:
        _per_room_df, daily_df = compute_kpis(run_dict)
        kpi_agg = aggregate_kpis(daily_df)
        kpi_row = kpi_agg.loc["_"]
    except Exception as e:
        raise RuntimeError(f"Failed to compute KPIs: {e}") from e

    # Extract LLM stats if provided
    llm_calls = 0
    llm_failures = 0
    tokens_input = 0
    tokens_output = 0
    tokens_total = 0

    if llm_log is not None:
        records = getattr(llm_log, "_records", [])
        llm_calls = len(records)
        llm_failures = sum(1 for r in records if not r.get("success", True))
        metrics_list = [r.get("metrics") for r in records if r.get("metrics")]
        if metrics_list:
            tokens_input = sum(m.get("input_tokens", 0) for m in metrics_list)
            tokens_output = sum(m.get("output_tokens", 0) for m in metrics_list)
            tokens_total = sum(m.get("total_tokens", 0) for m in metrics_list)

    # Compute failure rate
    llm_failure_rate_pct = (
        round(100.0 * llm_failures / llm_calls, 2) if llm_calls > 0 else 0.0
    )

    # Build row
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "controller": controller,
        "rooms": rooms_str,
        "n_days": n_days,
        "timestep_min": timestep,
        "config": config or "default",
        "seed_list": seed_list or "",
        "max_workers": "" if max_workers is None else int(max_workers),
        "model_id": model_id or "",
        "temperature": temperature if temperature is not None else "",
        "think": think if think is not None else "",
        "prompt_version": prompt_version or "",
        "served_upstream": served_upstream or "",
        "mean_co2_ppm": round(kpi_row["mean_co2_ppm"], 1),
        "max_co2_ppm": round(kpi_row["max_co2_ppm"], 1),
        "exceedance_ppm_min": round(kpi_row["exceedance_ppm_min"], 1),
        "pct_time_above_limit": round(kpi_row["pct_time_above_limit"], 2),
        "vent_ach_h": round(kpi_row["vent_ach_h"], 3),
        "air_vol_m3": round(kpi_row["air_vol_m3"], 1),
        "vent_efficiency": round(kpi_row["vent_efficiency"], 4)
        if not pd_isna(kpi_row["vent_efficiency"])
        else "",
        "llm_calls": llm_calls if llm_calls > 0 else "",
        "llm_failures": llm_failures if llm_failures > 0 else "",
        "llm_failure_rate_pct": llm_failure_rate_pct if llm_calls > 0 else "",
        "tokens_input": tokens_input if tokens_input > 0 else "",
        "tokens_output": tokens_output if tokens_output > 0 else "",
        "tokens_total": tokens_total if tokens_total > 0 else "",
        "elapsed_s": round(elapsed_s, 2),
        "output_dir": output_dir,
    }

    # Write or append to CSV
    if tracker_path is None:
        print("\n(tracker row skipped: tracker_path=None)")
        return

    tracker_path.parent.mkdir(parents=True, exist_ok=True)
    _migrate_header(tracker_path)
    file_exists = tracker_path.exists()

    with tracker_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    print(f"\n✓ Logged to {tracker_path}")


def pd_isna(val: Any) -> bool:
    """Check if a value is NaN (handles both numpy and pandas NaN)."""
    try:
        import numpy as np

        return np.isnan(val)
    except (TypeError, ValueError):
        return False
