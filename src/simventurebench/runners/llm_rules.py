"""Phase 7: structured-strategy meta-controller — single shared simulation.

A single BuildingSimulator runs all rooms in ``simventurebench.protocol.config`` simultaneously
with one shared population. Each room runs a StrategyController that evaluates a
rule-based ventilation strategy in pure Python every step — NO LLM calls during the
day. At each day boundary the day is scored deterministically and a cloud LLM
(the StrategyReviser) revises each room's strategy for the next day.

Cost/latency: only ~len(ROOMS) × N_DAYS cloud calls TOTAL (one per room per day),
versus ~len(ROOMS) × N_DAYS × steps-per-working-day for per-step LLM control — two
orders of magnitude fewer calls, and zero daytime latency. Even a strong model is a
few dollars.

It mirrors simventurebench.runners.llm_lessons so KPIs are computed over all days exactly
like the PID / MPC / lesson-loop baselines.

Requires OPENAI_API_KEY / ANTHROPIC_API_KEY in .env.

Run from the repo root:
    python -m simventurebench.runners.llm_rules
"""
from simventurebench import paths
from simventurebench.arms import ARMS
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm


from dotenv import load_dotenv

load_dotenv(paths.ENV_FILE)

from simventurebench.analysis.pairing import assert_paired
from simventurebench.analysis.tracker import log_experiment
from simventurebench.analysis.kpi import ROOM_VOLUMES, compute_daily_kpis
from simventurebench.analysis.logger import ExperimentLogger, add_overwrite_flag, refuse_overwrite
from simventurebench.protocol.config import CONFIG, ROOMS, N_DAYS, TIMESTEP, MAX_WORKERS
from simventurebench.protocol.seeds import SEED_LIST_ID, SEED_LIST_SUFFIX, seed_day
from simventurebench.protocol.sensor_noise import NIGHTLY_NOISE_SEED, NoisySensor
from simventurebench.sim.simulator import BuildingSimulator
from simventurebench.protocol.ventilation import CO2_OPERATING_TARGET
from simventurebench.llm.prompts import PROMPT_VERSION
from simventurebench.llm.parallel import map_rooms, resolve_workers
from simventurebench.llm.providers import PROVIDERS, model_suffix, provider_tag, require_server, resolve_model_id
from simventurebench.protocol.config import PROVIDER as _SHARED_PROVIDER, MODEL as _SHARED_MODEL
from simventurebench.llm.schemas import VentilationStrategy
from simventurebench.llm.strategist import WASTE_MARGIN, StrategyReviser
from simventurebench.llm.strategy_controller import StrategyController, _default_strategy
from simventurebench.llm.utils import bucketize_day

# ── Experiment parameters ─────────────────────────────────────────────
OUTPUT_PREFIX = "llm_rules_"
# ── LLM provider (one call per room per day) ──
# Follows simventurebench.protocol.config by default, so Meta switches with every other arm.
# The protocol targets ministral-8b, which is what the shared config selects.
# To run another model deliberately, pass --provider and --model rather than
# editing protocol.config.
PROVIDER    = _SHARED_PROVIDER
TEMPERATURE = 0.0
HISTORY_DEPTH = 3             # days of KPI history sent to the reviser
# ── Output (anchored to repo root so any CWD works) ──
def default_output_dir(provider: str, model: str) -> str:
    """The run of record's folder; a run on another provider or model gets one of its own."""
    return str(paths.RESULTS / (ARMS["llm_rules"].folder + model_suffix(provider, model) + SEED_LIST_SUFFIX))


OUTPUT_DIR     = default_output_dir(_SHARED_PROVIDER, _SHARED_MODEL)   # the run of record (v7)
# Shared production history. Pass --no-tracker for smoke tests and probes.
TRACKER_PATH   = str(paths.TRACKER)
CONTROLLER_TAG = "llm_rules"


def _tracker_dir(output_dir: str) -> str:
    """Return the repo-relative form of ``output_dir`` for the tracker row.

    Falls back to the path as given when it lies outside the repo -- which is
    what ``--output-dir /tmp/...`` does on a smoke test.
    """
    try:
        return str(Path(output_dir).resolve().relative_to(paths.ROOT))
    except ValueError:
        return output_dir


class KeepStrategy:
    """No-LLM control for LLM-Meta: the table of each room is never revised.

    Stands where :class:`StrategyReviser` would, so the default table, its override
    at the limit and the nightly bookkeeping stay as they are and only the revisions
    are removed.
    """

    def revise(self, facts: dict, strategy: VentilationStrategy) -> VentilationStrategy:
        """Return the strategy unchanged; the day's facts are ignored."""
        return strategy

    def print_cost_summary(self) -> None:
        """Print the (empty) call summary."""
        print("\n── Default table only (no LLM): 0 calls ──")


def _save_strategy_log(records: list[dict], output_dir: str) -> None:
    """Write one JSONL entry per room per day (the strategy after revision)."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    jsonl_path = path / "strategy_log.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    print(f"  Strategy log   → {jsonl_path}")


def run_experiment(
    *,
    n_days: int = N_DAYS,
    output_dir: str = OUTPUT_DIR,
    tracker_path: str | None = TRACKER_PATH,
    max_workers: int | None = MAX_WORKERS,
    waste_evidence: bool = True,
    provider: str = PROVIDER,
    model: str = _SHARED_MODEL,
    sensor_sigma: float = 0.0,
    default_table_only: bool = False,
) -> str:
    """Run the multi-room meta-controller arm.

    The nightly revision loop runs CONCURRENTLY across rooms. There is one call
    per room per day, so the win is modest in call count but large in wall-clock:
    the reviser call was measured at ~21 s, making a 100-day run's 400 calls a ~2.4 h serial
    job against ~40 min at 4 workers.

    Args:
        n_days: Simulated days. Short runs are for smoke tests, never for
            reported numbers.
        output_dir: Results directory. Override it to run twice without the
            second run overwriting the first.
        tracker_path: None skips the tracker row. Pass None for anything that
            is not a production run.
        max_workers: Concurrent per-room revision calls. ⚠️ RESULT-AFFECTING,
            not just a speed knob -- runs are comparable only at equal worker
            counts. Recorded in the tracker row.
        provider: LLM provider for the reviser (default: the shared config's).
        model: Logical model name or provider id (default: the shared config's).
        sensor_sigma: CO2 sensor noise [ppm] on what the rule table reads at every
            step, including its override at the limit, and on the day's readings
            the reviser is shown at night; the plant and the scored
            log stay on the true concentration.
        default_table_only: No-LLM control: :class:`KeepStrategy` replaces the
            reviser, so every room keeps its default table for the whole run.

    Returns:
        The output directory written to.
    """
    t0 = time.perf_counter()
    model_id = resolve_model_id(provider, model)
    workers = resolve_workers(provider, max_workers)

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    sim = BuildingSimulator(config=CONFIG, rooms=ROOMS, timestep=TIMESTEP)
    logger = ExperimentLogger(rooms=ROOMS, n_days=n_days, timestep=TIMESTEP)
    reviser = (KeepStrategy() if default_table_only else
               StrategyReviser(provider=provider, model_id=model_id, temperature=TEMPERATURE,
                               waste_evidence=waste_evidence))

    controllers = {r: StrategyController(_default_strategy(r)) for r in ROOMS}
    sensor = NoisySensor(sigma_ppm=sensor_sigma)
    nightly_sensor = NoisySensor(sigma_ppm=sensor_sigma, seed=NIGHTLY_NOISE_SEED)
    history: dict[int, list[dict]] = {r: [] for r in ROOMS}
    strategy_records: list[dict] = []

    steps_per_day = 1440 // TIMESTEP
    seed_day(0)
    sim.reset()

    for day in tqdm(range(n_days), desc="LLM meta days", position=0):
        for ctrl in controllers.values():
            ctrl.reset()  # harmless — strategy persists across the day

        with tqdm(total=steps_per_day, desc=f"  Day {day}", position=1, leave=False) as step_bar:
            while not sim.day_complete:
                if sim.in_working_hours:
                    obs = sensor.read(sim.co2)
                    vent = {
                        r: controllers[r](obs[r], time_of_day=sim.time_of_day)
                        for r in ROOMS
                    }
                else:
                    vent = {r: 0.0 for r in ROOMS}

                co2_max = max(sim.co2.values())
                sim.step(vent)
                logger.record(sim.day, sim.time_of_day, sim.co2, vent, sim.people)
                step_bar.update(1)
                step_bar.set_postfix(co2_max=f"{co2_max:.0f}")

        if day + 1 < n_days:
            seed_day(day + 1)
            sim.next_day()

        # ── Day-boundary: score each room and revise its strategy ──
        # Scoring is cheap and stays serial; only the ~21 s LLM call fans out.
        facts_by_room: dict[int, dict] = {}
        for r in ROOMS:
            co2_wh, ach_wh, minutes_wh = logger.working_hours_arrays(r, day)
            seen = nightly_sensor.read(dict(enumerate(co2_wh)))  # per room, in room order
            co2_wh = np.fromiter(seen.values(), float, len(seen))
            kpis = compute_daily_kpis(co2_wh, ach_wh, TIMESTEP, ROOM_VOLUMES[r])
            # The reviser's rules are written against the operating target, but
            # compute_daily_kpis reports excursions only against the scored limit.
            # Without this the reviser is graded in a frame it is not steering in.
            kpis["pct_time_above_target"] = round(
                float((co2_wh > CO2_OPERATING_TARGET).mean() * 100), 2
            )
            # v7: the share of the day's air delivered while CO2 was well below the target.
            total_ach = float(ach_wh.sum())
            kpis["pct_vent_wasted"] = round(
                float(ach_wh[co2_wh < CO2_OPERATING_TARGET - WASTE_MARGIN].sum()) / total_ach * 100
                if total_ach > 0 else 0.0, 1
            )
            facts_by_room[r] = {
                "day": day,
                "room_id": r,
                "kpis": kpis,
                "buckets": bucketize_day(co2_wh, ach_wh, minutes_wh),
                "history": history[r][-HISTORY_DEPTH:],
            }

        # `reviser` is shared across the workers. Safe: the shared Agno model was
        # measured at 4 workers (2.28 calls/s, no collapse), it builds a fresh
        # Agent per call, and its counters are lock-guarded. Each call touches
        # only its own room's facts and strategy.
        revisions = map_rooms(
            lambda r: reviser.revise(facts_by_room[r], controllers[r].strategy),
            ROOMS, max_workers=workers,
        )

        # Applied in ROOMS order on this thread, so the controllers, the KPI
        # history and strategy_log.jsonl are written identically regardless of
        # which revision returned first.
        for r in ROOMS:
            new_strategy = revisions[r]
            if isinstance(new_strategy, BaseException):
                # revise() already swallows its own failures and returns the
                # current strategy; reaching here means the worker itself died.
                new_strategy = controllers[r].strategy
            controllers[r].set_strategy(new_strategy)
            kpis = facts_by_room[r]["kpis"]
            history[r].append(kpis)
            strategy_records.append({
                "day": day,
                "room": r,
                "max_co2_ppm": kpis["max_co2_ppm"],
                "vent_ach_h": kpis["vent_ach_h"],
                "rules": [rule.model_dump() for rule in new_strategy.rules],
                "time_overrides": {
                    label: [rule.model_dump() for rule in rules]
                    for label, rules in new_strategy.time_overrides.items()
                },
                "reasoning": new_strategy.reasoning,
            })

    elapsed_s = time.perf_counter() - t0

    logger.save(output_dir, prefix=OUTPUT_PREFIX)
    _save_strategy_log(strategy_records, output_dir)
    print(f"Saved to {output_dir}/")
    logger.print_summary()
    reviser.print_cost_summary()

    log_experiment(
        controller=CONTROLLER_TAG + ("_default_only" if default_table_only else "")
        + ("" if waste_evidence else "_nowaste")
        + (f"_noise{sensor_sigma:g}" if sensor_sigma else ""),
        rooms=ROOMS,
        n_days=n_days,
        timestep=TIMESTEP,
        config=CONFIG,
        seed_list=SEED_LIST_ID,
        logger=logger,
        elapsed_s=elapsed_s,
        output_dir=_tracker_dir(output_dir),
        model_id="none (default table only)" if default_table_only else provider_tag(provider, model_id),
        temperature=TEMPERATURE,
        prompt_version=f"phase7-{PROMPT_VERSION}",
        max_workers=workers,
        tracker_path=tracker_path,
    )
    assert_paired(output_dir, OUTPUT_PREFIX)

    return output_dir


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--days", type=int, default=N_DAYS,
                        help=f"simulated days (default {N_DAYS})")
    parser.add_argument("--output-dir", default=None,
                        help=f"results directory (default {OUTPUT_DIR}, suffixed for another provider or model)")
    parser.add_argument("--max-workers", type=int, default=None,
                        help="concurrent per-room revision calls; RESULT-AFFECTING, "
                             "runs are comparable only at equal worker counts")
    parser.add_argument("--provider", default=PROVIDER, choices=PROVIDERS,
                        help=f"reviser's LLM provider (default {PROVIDER})")
    parser.add_argument("--model", default=_SHARED_MODEL,
                        help=f"logical model name or provider id (default {_SHARED_MODEL})")
    parser.add_argument("--no-tracker", action="store_true",
                        help="skip the tracker row (use for smoke tests and probes)")
    parser.add_argument("--no-waste-evidence", action="store_true",
                        help="pre-v7 prompts: the reviser is not shown its wasted ventilation (v7 shows it)")
    parser.add_argument("--sensor-sigma", type=float, default=0.0,
                        help="CO2 sensor noise [ppm] on the rule table's readings and the nightly summary")
    parser.add_argument("--default-table-only", action="store_true",
                        help="no-LLM control: the default table is never revised")
    add_overwrite_flag(parser)
    args = parser.parse_args()
    output_dir = args.output_dir or default_output_dir(args.provider, args.model)
    refuse_overwrite(output_dir, OUTPUT_PREFIX, args.overwrite)
    if not args.default_table_only:
        require_server(args.provider)

    run_experiment(
        n_days=args.days,
        output_dir=output_dir,
        tracker_path=None if args.no_tracker else TRACKER_PATH,
        max_workers=MAX_WORKERS if args.max_workers is None else args.max_workers,
        waste_evidence=not args.no_waste_evidence,
        provider=args.provider,
        model=args.model,
        sensor_sigma=args.sensor_sigma,
        default_table_only=args.default_table_only,
    )


if __name__ == "__main__":
    main()
