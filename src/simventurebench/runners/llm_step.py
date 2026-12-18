"""Multi-room Phase 2 LLM controller — single shared simulation.

A single BuildingSimulator runs all 14 rooms simultaneously with one shared
population of 60 agents. Each room has its own StatefulController.
Controllers are active during working hours only; mechanical ventilation is off
outside that window. All controllers reset at the start of each day.

The four rooms are independent within a timestep, so their LLM calls are issued
concurrently -- 4 workers locally (measured 2.28x, output bit-identical to
serial). Hosted runs default to SERIAL: concurrent OpenRouter calls are only
80-90 % reproducible. See simventurebench.llm.parallel.

Run from the repo root:
    python -m simventurebench.runners.llm_step
"""
from simventurebench import paths
import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from tqdm import tqdm


from simventurebench.protocol.seeds import SEED_LIST_ID, SEED_LIST_SUFFIX, seed_day
from simventurebench.sim.simulator import BuildingSimulator
from simventurebench.analysis.logger import ExperimentLogger, add_overwrite_flag, refuse_overwrite
from simventurebench.llm.base_controller import BaseLLMController
from simventurebench.llm.stateful_controller import StatefulController
from simventurebench.llm.interaction_logger import LLMInteractionLogger
from simventurebench.llm.prompts import PROMPT_VERSION
from simventurebench.analysis.tracker import log_experiment
from simventurebench.llm.parallel import map_rooms, resolve_workers
from simventurebench.llm.providers import (
    LOCAL_PROVIDERS, PROVIDERS, model_suffix, provider_tag, require_server, resolve_model_id,
)
from simventurebench.analysis.pairing import assert_paired
from simventurebench.protocol.stress_profiles import PROFILES, STRESS_RESULTS_ROOT, force_profile
from simventurebench.protocol.config import (
    CONFIG, ROOMS, N_DAYS, TIMESTEP, PROVIDER, MODEL, MAX_WORKERS,
)
from dotenv import load_dotenv

load_dotenv(paths.ENV_FILE)  # the hosted providers' API keys

# ── Experiment parameters ─────────────────────────────────────────────
OUTPUT_DIR    = str(paths.RESULTS / "llm_step")
OUTPUT_PREFIX = "llm_step_"
# Shared production history. Set to None for smoke tests and probes.
TRACKER_PATH  = str(paths.TRACKER)
# ── LLM model parameters (provider + model default to protocol.config's; --provider, --model) ──
TEMPERATURE   = 0.0
THINK         = False
TREND_WINDOW  = 3
# ─────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Arm:
    """What differs between the arms this runner drives; the loop is shared."""
    make_controller: Callable[[], BaseLLMController]
    output_dir: str
    prefix: str
    tag: str
    provider: str  # decides the worker count: hosted providers run serially
    model_tag: str
    temperature: float | None
    think: bool | None


def stateful_arm(provider: str = PROVIDER, model: str = MODEL) -> Arm:
    """The LLM-Step arm on a provider and model; the defaults are the run of record's.

    Args:
        provider: One of :data:`simventurebench.llm.providers.PROVIDERS`.
        model: A logical name of the model registry, or any id the provider serves.
    """
    model_id = resolve_model_id(provider, model)
    return Arm(
        make_controller=lambda: StatefulController(
            model_id=model_id,
            provider=provider,
            temperature=TEMPERATURE,
            think=THINK,
            trend_window=TREND_WINDOW,
            timestep=TIMESTEP,
        ),
        output_dir=OUTPUT_DIR, prefix=OUTPUT_PREFIX, tag="llm_step", provider=provider,
        model_tag=provider_tag(provider, model_id), temperature=TEMPERATURE, think=THINK,
    )


#: The arms this runner drives, by name: each builds its :class:`Arm` for a provider and model.
ARMS: dict[str, Callable[[str, str], Arm]] = {"stateful": stateful_arm}


def run_experiment(
    *,
    arm: str = "stateful",
    n_days: int = N_DAYS,
    output_dir: str | None = None,
    tracker_path: str | None = TRACKER_PATH,
    max_workers: int | None = MAX_WORKERS,
    stress_profile: str | None = None,
    provider: str = PROVIDER,
    model: str = MODEL,
) -> str:
    """Run the multi-room stateful arm.

    Args:
        arm: A key of :data:`ARMS`.
        n_days: Simulated days. Short runs are for smoke tests and the
            determinism gate, never for reported numbers.
        output_dir: Results directory, None for the arm's default. Override it to
            run twice without the second run overwriting the first -- which is
            what comparing two runs requires.
        tracker_path: None skips the tracker row. Pass None for anything
            that is not a production run.
        max_workers: Concurrent per-room calls. RESULT-AFFECTING, not a speed
            knob: two runs are comparable only at the same worker count.
        stress_profile: One of :data:`simventurebench.protocol.stress_profiles.PROFILES` forced into
            every room in place of the seeded agents. One day only.
        provider: The LLM provider; the default is the run of record's.
        model: A logical model name or any id the provider serves; the default is the
            run of record's.

    Returns:
        The output directory written to.
    """
    t0 = time.perf_counter()
    spec = ARMS[arm](provider, model)
    output_dir = output_dir or spec.output_dir

    workers = resolve_workers(spec.provider, max_workers)
    print(f"arm={arm}  model={spec.model_tag}  workers={workers}"
          + ("  (serial: concurrent hosted calls are not reproducible)"
             if workers == 1 and spec.provider not in LOCAL_PROVIDERS else ""))

    sim = BuildingSimulator(config=CONFIG, rooms=ROOMS, timestep=TIMESTEP)
    logger = ExperimentLogger(rooms=ROOMS, n_days=n_days, timestep=TIMESTEP)
    llm_log = LLMInteractionLogger()
    controllers = {r: spec.make_controller() for r in ROOMS}

    steps_per_day = 1440 // TIMESTEP
    seed_day(0)
    sim.reset()
    if stress_profile:
        force_profile(sim, stress_profile)
    cum_tokens = 0

    for day in tqdm(range(n_days), desc="LLM multi shared days", position=0):
        for ctrl in controllers.values():
            ctrl.reset()

        with tqdm(total=steps_per_day, desc=f"  Day {day}", position=1, leave=False) as step_bar:
            while not sim.day_complete:
                is_working = sim.in_working_hours
                if is_working:
                    vent: dict[int, float] = {}
                    step_ok = True
                    # Concurrent across rooms; map_rooms keys the result in ROOMS
                    # order regardless of which call returned first, so the log
                    # below stays byte-comparable between runs.
                    tod = sim.time_of_day
                    results = map_rooms(
                        lambda r: controllers[r](sim.co2[r], time_of_day=tod),
                        ROOMS, max_workers=workers,
                    )
                    for r in ROOMS:
                        res = results[r]
                        if isinstance(res, BaseException):
                            vent[r] = 0.0
                            step_ok = False
                            continue
                        vent[r] = res
                        li = controllers[r].last_interaction
                        if li is not None:
                            llm_log.record(
                                day=day,
                                room=r,
                                minute=sim.time_of_day,
                                **li,
                            )
                            m = li["metrics"]
                            if m:
                                cum_tokens += m["total_tokens"]
                            if not li["success"]:
                                step_ok = False
                else:
                    vent = {r: 0.0 for r in ROOMS}

                co2_max = max(sim.co2.values())
                sim.step(vent)
                logger.record(sim.day, sim.time_of_day, sim.co2, vent, sim.people)
                step_bar.update(1)
                if is_working:
                    step_bar.set_postfix(
                        co2_max=f"{co2_max:.0f}",
                        tok=f"{cum_tokens:,}",
                        ok=step_ok,
                    )

        if day + 1 < n_days:
            seed_day(day + 1)
            sim.next_day()

    elapsed_s = time.perf_counter() - t0

    logger.save(output_dir, prefix=spec.prefix)
    llm_log.save(output_dir, prefix=spec.prefix)
    print(f"Saved to {output_dir}/")
    logger.print_summary()
    llm_log.print_summary()

    log_experiment(
        controller=spec.tag,
        rooms=ROOMS,
        n_days=n_days,
        timestep=TIMESTEP,
        config=CONFIG,
        seed_list=SEED_LIST_ID,
        max_workers=workers,
        logger=logger,
        elapsed_s=elapsed_s,
        output_dir=output_dir,
        model_id=spec.model_tag,
        temperature=spec.temperature,
        think=spec.think,
        prompt_version=PROMPT_VERSION,
        llm_log=llm_log,
        tracker_path=tracker_path,
    )
    if not stress_profile:  # a forced profile replaces the seeded occupancy by design
        assert_paired(output_dir, spec.prefix)

    return output_dir


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--arm", choices=ARMS, default="stateful",
                        help="the arm to run (default: the LLM-Step arm)")
    parser.add_argument("--replicate", type=int, default=None,
                        help="replicate number, appended to the default results directory as _repeatN")
    parser.add_argument("--days", type=int, default=N_DAYS,
                        help=f"simulated days (default {N_DAYS})")
    parser.add_argument("--output-dir", default=None,
                        help="override the results directory")
    parser.add_argument("--max-workers", type=int, default=None,
                        help="concurrent per-room calls; RESULT-AFFECTING, "
                             "runs are comparable only at equal worker counts")
    parser.add_argument("--no-tracker", action="store_true",
                        help="skip the tracker row (use for smoke tests and probes)")
    parser.add_argument("--stress-profile", choices=PROFILES, default=None,
                        help="force a Pistochini profile into every room for one day; "
                             f"results under {STRESS_RESULTS_ROOT}/")
    parser.add_argument("--provider", default=PROVIDER, choices=PROVIDERS,
                        help=f"LLM provider (default {PROVIDER})")
    parser.add_argument("--model", default=MODEL,
                        help=f"logical model name or any id the provider serves (default {MODEL})")
    add_overwrite_flag(parser)
    args = parser.parse_args()
    if args.stress_profile and args.days != 1:
        parser.error("--stress-profile runs exactly one day: pass --days 1")
    default_dir = ARMS[args.arm]().output_dir + model_suffix(args.provider, args.model)
    if args.replicate is not None:
        default_dir = f"{default_dir}_repeat{args.replicate}"
    output_dir = args.output_dir or f"{default_dir}{SEED_LIST_SUFFIX}"
    if args.stress_profile and args.output_dir is None:
        output_dir = f"{STRESS_RESULTS_ROOT}/{Path(default_dir).name}_stress-{args.stress_profile}{SEED_LIST_SUFFIX}"
    refuse_overwrite(output_dir, ARMS[args.arm]().prefix, args.overwrite)
    require_server(args.provider)

    run_experiment(
        arm=args.arm,
        n_days=args.days,
        output_dir=output_dir,
        tracker_path=None if args.no_tracker else TRACKER_PATH,
        max_workers=MAX_WORKERS if args.max_workers is None else args.max_workers,
        stress_profile=args.stress_profile,
        provider=args.provider,
        model=args.model,
    )


if __name__ == "__main__":
    main()
