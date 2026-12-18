"""Multi-room Phase 6 lesson-loop controller — single shared simulation.

A single BuildingSimulator runs all rooms in ``simventurebench.protocol.config`` simultaneously
with one shared population. Each room has its own LessonController plus its
own markdown LessonStore. At every day boundary each room's day is scored
deterministically and a reflector distils lessons into that room's spine; the
controllers reload their lessons at the start of the next day — continuous,
flat learning across all N_DAYS (no freeze), matching the structure of
simventurebench.runners.llm_step so KPIs are computed over all days exactly like
the PID / MPC / stateful baselines.

Per-room LLM calls -- control and nightly reflection -- are issued concurrently,
4 workers locally and serial when hosted (see simventurebench.llm.parallel for why). Set
PROVIDER in simventurebench.protocol.config: "lmstudio" local, "openrouter" hosted (
needs OPENROUTER_API_KEY in .env). The nightly reflection adds one LLM call
per room per day (negligible vs the per-step control calls).

Run from the repo root:
    python -m simventurebench.runners.llm_lessons
"""
from simventurebench import paths
from simventurebench.arms import ARMS
import os
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm


from dotenv import load_dotenv

load_dotenv(paths.ENV_FILE)  # OPENROUTER_API_KEY for PROVIDER="openrouter"

from simventurebench.analysis.tracker import log_experiment
from simventurebench.analysis.kpi import ROOM_VOLUMES, compute_daily_kpis
from simventurebench.analysis.logger import ExperimentLogger, add_overwrite_flag, refuse_overwrite
from simventurebench.protocol.config import (
    CONFIG, ROOMS, N_DAYS, TIMESTEP, PROVIDER, MODEL,
    MAX_WORKERS, REQUEST_TIMEOUT_S, OVER_VENT_FLOOR,
)
from simventurebench.llm.ablation_cells import CELL_ORDER, get_cell
from simventurebench.llm.parallel import map_rooms, resolve_workers
from simventurebench.llm.providers import (
    LOCAL_PROVIDERS, MODEL_REGISTRY, build_model, folder_safe, provider_tag, require_server, resolve_model_id,
)
from simventurebench.protocol.seeds import SEED_LIST_ID, SEED_LIST_SUFFIX, SEEDS, seed_day
from simventurebench.analysis.pairing import assert_paired
from simventurebench.protocol.sensor_noise import NIGHTLY_NOISE_SEED, NoisySensor
from simventurebench.sim.simulator import BuildingSimulator
from simventurebench.protocol.stress_profiles import PROFILES, STRESS_RESULTS_ROOT, force_profile
from simventurebench.llm.evaluator import DeterministicEvaluator
from simventurebench.llm.interaction_logger import LLMInteractionLogger
from simventurebench.llm.lesson_controller import LessonController
from simventurebench.llm.lesson_store import LessonStore
from simventurebench.llm.prompts import PROMPT_VERSION
from simventurebench.llm.prompts import LOOP_FIXES, METHOD_LOOP_FIXES
from simventurebench.llm.reflector import DeterministicReflector, LLMReflector, PureLLMReflector
from simventurebench.llm.utils import bucketize_day, print_nightly_stats, save_nightly_stats

# ── Experiment parameters ─────────────────────────────────────────────
OUTPUT_PREFIX = "llm_lessons_"
#: One JSON line per room per night: what the reflector proposed, what the store
#: kept, and the block the next day's control prompt shows. Added 2026-09-24 after
#: a development run's day-27 regression could only be inferred -- the store rewrites guidance in
#: place and silently drops new patterns once full.
LESSON_HISTORY = "lesson_history.jsonl"
# ── LLM provider (switch local ↔ remote without touching the loop) ──
# PROVIDER and MODEL live in simventurebench.protocol.config so every runner switches
# together; --model overrides MODEL for one run (the ablation's second model). Ids are
# resolved from the registry -- one logical name, one lookup. The nightly
# reflection runs on the same injected model as the control call, so this runner
# ignores protocol.config.REFLECT_MODEL rather than log an id it never calls.
# ── LLM model parameters ────────────────────────────────────────────
REFLECTOR     = "full_findings"     # default cell; --cell picks another from CELL_ORDER
TEMPERATURE   = 0.0
THINK         = False
TREND_WINDOW  = 3                   # Matches runners.llm_step
# ── Lesson-loop parameters ──────────────────────────────────────────
MAX_LESSONS   = 5                   # Lessons retained / injected per room
# ── Output (anchored to repo root so any CWD works) ──
OUTPUT_DIR     = str(paths.RESULTS / ARMS["llm_lessons"].folder)   # the run of record (v6, default cell)
# Shared production history. Pass --no-tracker for smoke tests and probes.
TRACKER_PATH   = str(paths.TRACKER)
#: The nightly reflector reads the day through the same sensor as the controller, but
#: from its own stream: sharing one would make the control readings depend on how
#: many nightly draws came before them, and noise is i.i.d. so nothing is lost.
REFLECTOR_NOISE_SEED = NIGHTLY_NOISE_SEED


def _tracker_dir(output_dir: str) -> str:
    """Return the repo-relative form of ``output_dir`` for the tracker row.

    Falls back to the path as given when it lies outside the repo -- which is
    what ``--output-dir /tmp/...`` does on a smoke test.
    """
    try:
        return str(Path(output_dir).resolve().relative_to(paths.ROOT))
    except ValueError:
        return output_dir


def _cell_suffix(cell: str) -> str:
    """Directory and controller-tag suffix of an ablation cell; empty for the default."""
    return "" if cell == REFLECTOR else f"_{cell}"


def _memory_suffix(max_lessons: int, min_support: int | None) -> str:
    """Directory and controller-tag suffix of the lesson-store knobs; empty at the defaults.

    ``min_support`` is tagged whenever it is set explicitly, even when it happens
    to equal the cell's own gate: otherwise a swept run would land in the default
    cell's directory and overwrite it.
    """
    return ((f"_cap{max_lessons}" if max_lessons != MAX_LESSONS else "")
            + (f"_sup{min_support}" if min_support is not None else ""))


def _build_llm_model(model_id: str):
    """Build the run's model and its tracker tag.

    One path for every provider. The old version returned None for the local provider so each
    component would build its own local model -- a special case that existed only
    because the provider was hardcoded inside the components. Now that they take
    ``provider=``, the model is built once here and injected for all providers.
    Registry, routing pin and tagging: :mod:`simventurebench.llm.providers`.

    Args:
        model_id: Provider-specific id, already resolved from the registry.

    Returns:
        ``(model, tag)`` -- the Agno model and its ``provider/model-id`` tag.
    """
    model = build_model(PROVIDER, model_id, temperature=TEMPERATURE,
                        timeout=REQUEST_TIMEOUT_S, think=THINK)
    return model, provider_tag(PROVIDER, model_id)




def _fixes_suffix(loop_fixes: frozenset[str]) -> str:
    """Suffix naming how the Loop fixes differ from the method of record (v6); empty when they match."""
    off = [fix for fix in LOOP_FIXES if fix in METHOD_LOOP_FIXES and fix not in loop_fixes]
    on = [fix for fix in LOOP_FIXES if fix not in METHOD_LOOP_FIXES and fix in loop_fixes]
    return (f"_without-{'-'.join(off)}" if off else "") + (f"_with-{'-'.join(on)}" if on else "")


def _append_lesson_history(path: Path, night: int, stores: dict, proposed: dict) -> None:
    """Snapshot every room's store after ``night``'s reflection (see LESSON_HISTORY)."""
    with open(path, "a") as history:
        for room, store in stores.items():
            offered = proposed.get(room)
            ok = offered and not isinstance(offered, BaseException)
            history.write(json.dumps({
                "night": night, "room": room,
                "proposed": [lesson.model_dump() for lesson in offered] if ok else [],
                "kept": [lesson.model_dump() for lesson in store.current()],
                "pool": [lesson.model_dump() for lesson in store.pool()],
                "rejected_out_of_range": [lesson.model_dump() for lesson in store.last_rejected],
                "held_by_step_limit": [lesson.model_dump() for lesson in store.last_held],
                "rendered": store.render_block(),
            }) + "\n")


def run_experiment(
    *,
    n_days: int = N_DAYS,
    output_dir: str = OUTPUT_DIR,
    tracker_path: str | None = TRACKER_PATH,
    max_workers: int | None = MAX_WORKERS,
    over_vent_floor: float = OVER_VENT_FLOOR,
    sensor_sigma: float = 0.0,
    reflector_true_co2: bool = False,
    stress_profile: str | None = None,
    lessons_from: str | None = None,
    model: str = MODEL,
    cell: str = REFLECTOR,
    day_offset: int = 0,
    max_lessons: int = MAX_LESSONS,
    min_support: int | None = None,
    loop_fixes: frozenset[str] = METHOD_LOOP_FIXES,
) -> str:
    """Run the multi-room lesson-loop arm.

    Args:
        n_days: Simulated days. Short runs are for smoke tests and probes,
            never for reported numbers.
        output_dir: Results directory. Override it to run twice without the
            second run overwriting the first -- which is what comparing two
            runs requires. Note the per-room
            ``lessons_room*.md`` files live here too, so a fresh directory is
            also how a run starts without inherited lessons.
        tracker_path: None skips the tracker row. Pass None for anything that
            is not a production run.
        max_workers: Concurrent per-room calls, used for both the control step
            and the nightly reflection. RESULT-AFFECTING, not a speed knob.
        over_vent_floor: CO2 floor below which the DeterministicEvaluator calls
            ventilation wasteful. See :mod:`simventurebench.protocol.config` -- the
            default is inherited from the old 800 ppm setup, kept as a fraction
            of the outdoor-to-target band.
        sensor_sigma: CO2 sensor noise [ppm]. Both the control call
            and the nightly reflection see noisy readings; the logger and the
            KPIs keep the true concentration.
        reflector_true_co2: The nightly reflection reads the true concentration
            while the control call stays noisy. Isolates the learning channel
            of the noise damage in the LLM-Lessons noise runs.
        stress_profile: One of :data:`simventurebench.protocol.stress_profiles.PROFILES` forced into
            every room in place of the seeded agents. One day only.
        lessons_from: Directory whose ``lessons_room*.md`` are copied in at day 0,
            so a run starts from a trained loop instead of an empty store. The
            source is only read.
        model: Logical model name from the provider registry, used for both
            the control call and the nightly reflection.
        cell: Reflector-ablation cell, one of
            :data:`simventurebench.llm.ablation_cells.CELL_ORDER`.
        day_offset: Day ``d`` of this run uses seed-list entry
            ``day_offset + d``. The ablation's replicates take disjoint windows of the
            shared list, so each stays paired day-by-day with the 100-day arms.
        max_lessons: The loop's memory budget. One number drives three
            coupled things: how many lessons the reflector is asked for, how
            many of its reply are kept, and how many the store retains -- and
            ``LessonStore.update`` *drops* the rest, so a lower cap forgets
            rather than hides.
        min_support: Corroboration a lesson needs before it is rendered into the
            control prompt. None keeps the cell's own gate, which is the
            only sensible default outside the sweep -- ``pure_llm`` requires 2
            because an uncorroborated lesson from an unchecked reflector is
            noise.

    Returns:
        The output directory written to.
    """
    t0 = time.perf_counter()

    if day_offset < 0 or day_offset + n_days > len(SEEDS):
        raise ValueError(f"days {day_offset}..{day_offset + n_days - 1} fall outside the "
                         f"{len(SEEDS)}-entry seed list '{SEED_LIST_ID}'")
    if max_lessons < 1 or (min_support is not None and min_support < 1):
        raise ValueError(f"max_lessons and min_support are counts >= 1, "
                         f"got max_lessons={max_lessons}, min_support={min_support}")
    model_id = resolve_model_id(PROVIDER, model)
    llm_model, model_tag = _build_llm_model(model_id)
    workers = resolve_workers(PROVIDER, max_workers)
    _cell = get_cell(cell)
    support = _cell.min_support if min_support is None else min_support
    print(f"provider={PROVIDER}  model={model_id}  reflector={cell}  workers={workers}"
          + (f"  seeds from day {day_offset}" if day_offset else "")
          + (f"  memory cap={max_lessons} min_support={support}"
             if _memory_suffix(max_lessons, min_support) else "")
          + (f"  Loop fixes vs v6:{_fixes_suffix(loop_fixes)}" if loop_fixes != METHOD_LOOP_FIXES else "")
          + ("  (serial: concurrent hosted calls are not reproducible)"
             if workers == 1 and PROVIDER not in LOCAL_PROVIDERS else ""))

    sim = BuildingSimulator(config=CONFIG, rooms=ROOMS, timestep=TIMESTEP)
    logger = ExperimentLogger(rooms=ROOMS, n_days=n_days, timestep=TIMESTEP)
    llm_log = LLMInteractionLogger()

    _cell_kwargs = dict(model_id=model_id, provider=PROVIDER,
                        temperature=TEMPERATURE, think=THINK,
                        max_lessons=max_lessons, over_vent_floor=over_vent_floor,
                        model=llm_model, loop_fixes=loop_fixes)
    evaluator = None if _cell.build_evaluator is None else _cell.build_evaluator(**_cell_kwargs)
    reflector = _cell.build_reflector(**_cell_kwargs)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    history_path = Path(output_dir) / LESSON_HISTORY
    history_path.write_text("")  # one run per file: never append to a previous run's history
    stores = {
        r: LessonStore(
            f"{output_dir}/lessons_room{r}.md",
            room_id=r,
            max_lessons=max_lessons,
            # Per-cell unless --min-support overrides it; noisier cells
            # require corroboration before a lesson enters the prompt.
            min_support=support,
            fixes=loop_fixes,
        )
        for r in ROOMS
    }
    if lessons_from:
        if not Path(lessons_from).is_dir():
            raise FileNotFoundError(f"--lessons-from: no such directory {lessons_from}")
        # A room that learned nothing has no file: its store simply starts empty.
        seeded = [r for r in ROOMS if (Path(lessons_from) / f"lessons_room{r}.md").exists()]
        for r in seeded:
            shutil.copyfile(Path(lessons_from) / f"lessons_room{r}.md", f"{output_dir}/lessons_room{r}.md")
        print(f"  lessons seeded from {lessons_from} for rooms {seeded}")
    sensor = NoisySensor(sigma_ppm=sensor_sigma)
    reflector_sensor = NoisySensor(sigma_ppm=0.0 if reflector_true_co2 else sensor_sigma,
                                   seed=REFLECTOR_NOISE_SEED)
    controllers = {
        r: LessonController(
            lesson_store=stores[r],
            model_id=model_id,
            provider=PROVIDER,
            temperature=TEMPERATURE,
            think=THINK,
            trend_window=TREND_WINDOW,
            timestep=TIMESTEP,
            model=llm_model,
        )
        for r in ROOMS
    }

    steps_per_day = 1440 // TIMESTEP
    seed_day(day_offset)
    sim.reset()
    if stress_profile:
        force_profile(sim, stress_profile)
    cum_tokens = 0

    for day in tqdm(range(n_days), desc="LLM loop multi shared days", position=0):
        for ctrl in controllers.values():
            ctrl.reset()  # reloads each room's current lessons into its prompt

        with tqdm(total=steps_per_day, desc=f"  Day {day}", position=1, leave=False) as step_bar:
            while not sim.day_complete:
                is_working = sim.in_working_hours
                if is_working:
                    vent: dict[int, float] = {}
                    step_ok = True
                    tod = sim.time_of_day
                    obs = sensor.read(sim.co2)
                    results = map_rooms(
                        lambda r: controllers[r](obs[r], time_of_day=tod),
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
                            llm_log.record(day=day, room=r, minute=sim.time_of_day, **li)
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
            seed_day(day_offset + day + 1)
            sim.next_day()

        # ── Day-boundary learning: score each room and update its lessons ──
        # Concurrent across rooms. `evaluator` and `reflector` are shared, but both
        # are read-only during a call (no instance state is mutated; the reflector
        # builds a fresh Agent per call), and each room touches only its own store.
        # This is the larger of the two parallel sites: a reflection call costs
        # ~9 s against ~1 s for a control call.
        # Noise is drawn here, in ROOMS order on this thread, so the draws do not
        # depend on which worker runs first.
        day_arrays = {}
        for r in ROOMS:
            co2_wh, ach_wh, minutes_wh = logger.working_hours_arrays(r, day)
            seen = reflector_sensor.read(dict(enumerate(co2_wh)))
            day_arrays[r] = (np.fromiter(seen.values(), float, len(seen)), ach_wh, minutes_wh)

        def _reflect_room(r: int):
            co2_wh, ach_wh, minutes_wh = day_arrays[r]
            kpis = compute_daily_kpis(co2_wh, ach_wh, TIMESTEP, ROOM_VOLUMES[r])
            # day_arrays lets the reflector see what each lesson's window actually got.
            facts = {"day": day, "room_id": r, "kpis": kpis, "day_arrays": day_arrays[r]}
            if _cell.facts_key == "buckets":
                facts["buckets"] = bucketize_day(co2_wh, ach_wh, minutes_wh)
            else:
                facts["advice"] = evaluator.evaluate(co2_wh, ach_wh, minutes_wh, TIMESTEP, r, day)
            return reflector.reflect(facts, stores[r].current())

        reflections = map_rooms(_reflect_room, ROOMS, max_workers=workers)
        # Stores are updated in ROOMS order, in this thread, so lessons.md is
        # written identically regardless of which reflection returned first.
        for r in ROOMS:
            stores[r].last_rejected = []  # a quiet night must not re-report yesterday's rejections
            stores[r].last_held = []
            new_lessons = reflections[r]
            if isinstance(new_lessons, BaseException):
                continue
            if new_lessons:
                stores[r].update(new_lessons)
        _append_lesson_history(history_path, day, stores, reflections)

    elapsed_s = time.perf_counter() - t0

    logger.save(output_dir, prefix=OUTPUT_PREFIX)
    llm_log.save(output_dir, prefix=OUTPUT_PREFIX)
    print(f"Saved to {output_dir}/")
    logger.print_summary()
    llm_log.print_summary()
    print_nightly_stats(evaluator, reflector)
    save_nightly_stats(output_dir, evaluator, reflector)

    log_experiment(
        controller=f"llm_lessons{_cell_suffix(cell)}{_memory_suffix(max_lessons, min_support)}{_fixes_suffix(loop_fixes)}",
        rooms=ROOMS,
        n_days=n_days,
        timestep=TIMESTEP,
        config=CONFIG,
        seed_list=f"{SEED_LIST_ID}+{day_offset}" if day_offset else SEED_LIST_ID,
        max_workers=workers,
        logger=logger,
        elapsed_s=elapsed_s,
        output_dir=_tracker_dir(output_dir),
        model_id=model_tag,
        temperature=TEMPERATURE,
        think=THINK,
        prompt_version=PROMPT_VERSION,
        tracker_path=tracker_path,
        llm_log=llm_log,
    )
    if not stress_profile:  # a forced profile replaces the seeded occupancy by design
        assert_paired(output_dir, OUTPUT_PREFIX, day_offset)

    return output_dir


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--days", type=int, default=N_DAYS,
                        help=f"simulated days (default {N_DAYS})")
    parser.add_argument("--output-dir", default=OUTPUT_DIR,
                        help="override the results directory (also relocates lessons_room*.md)")
    parser.add_argument("--max-workers", type=int, default=None,
                        help="concurrent per-room calls; RESULT-AFFECTING, "
                             "runs are comparable only at equal worker counts")
    parser.add_argument("--over-vent-floor", type=float, default=OVER_VENT_FLOOR,
                        help=f"evaluator waste floor in ppm (default {OVER_VENT_FLOOR:.0f}, "
                             "inherited from the old 800 ppm setup as a fraction of the band)")
    parser.add_argument("--no-tracker", action="store_true",
                        help="skip the tracker row (use for smoke tests and probes)")
    parser.add_argument("--sensor-sigma", type=float, default=0.0,
                        help="CO2 sensor noise [ppm] on every LLM reading")
    parser.add_argument("--reflector-true-co2", action="store_true",
                        help="the nightly reflection reads true CO2; only the control call is noisy")
    parser.add_argument("--stress-profile", choices=PROFILES, default=None,
                        help="force a Pistochini profile into every room for one day; "
                             f"results under {STRESS_RESULTS_ROOT}/")
    parser.add_argument("--lessons-from", default=None,
                        help="start from this directory's lessons_room*.md (read only)")
    parser.add_argument("--model", default=MODEL,
                        help=f"model for control and reflection: a logical name ({', '.join(sorted(MODEL_REGISTRY))}) "
                             f"or any id the provider serves (default {MODEL})")
    parser.add_argument("--cell", choices=CELL_ORDER, default=REFLECTOR,
                        help=f"reflector-ablation cell (default {REFLECTOR})")
    parser.add_argument("--day-offset", type=int, default=0,
                        help="day d uses seed-list entry OFFSET+d; ablation replicates take disjoint windows")
    parser.add_argument("--max-lessons", type=int, default=MAX_LESSONS,
                        help=f"lessons requested, kept and retained per room "
                             f"(default {MAX_LESSONS}); a lower cap forgets, it does not hide")
    parser.add_argument("--min-support", type=int, default=None,
                        help="corroboration a lesson needs to enter the control prompt "
                             "(default: the cell's own gate)")
    parser.add_argument("--without-fix", action="append", choices=LOOP_FIXES, default=[],
                        help="switch one Loop fix off relative to v6 (repeatable); off is v4's behaviour")
    parser.add_argument("--with-fix", action="append", choices=LOOP_FIXES, default=[],
                        help="switch a fix on that v6 leaves off, e.g. range_prompt to reproduce v5")
    add_overwrite_flag(parser)
    args = parser.parse_args()
    loop_fixes = (METHOD_LOOP_FIXES | set(args.with_fix)) - set(args.without_fix)
    if args.day_offset < 0 or args.day_offset + args.days > len(SEEDS):
        parser.error(f"--day-offset + --days must stay within the {len(SEEDS)}-day seed list")
    if args.max_lessons < 1 or (args.min_support is not None and args.min_support < 1):
        parser.error("--max-lessons and --min-support are counts >= 1")
    if args.reflector_true_co2 and not args.sensor_sigma:
        parser.error("--reflector-true-co2 needs --sensor-sigma > 0: without noise it changes nothing")
    if args.stress_profile and args.days != 1:
        parser.error("--stress-profile runs exactly one day: pass --days 1")
    output_dir = args.output_dir
    if output_dir == OUTPUT_DIR:
        suffix = _cell_suffix(args.cell) + \
                 (f"_{folder_safe(args.model)}" if args.model != MODEL else "") + \
                 _memory_suffix(args.max_lessons, args.min_support) + \
                 _fixes_suffix(loop_fixes) + \
                 (f"_d{args.day_offset}" if args.day_offset else "") + \
                 (f"_noise{args.sensor_sigma:g}" if args.sensor_sigma else "") + \
                 ("_reftrue" if args.reflector_true_co2 else "") + \
                 ("_trained" if args.lessons_from else "")
        output_dir = (f"{STRESS_RESULTS_ROOT}/{Path(OUTPUT_DIR).name}{suffix}_stress-{args.stress_profile}"
                      if args.stress_profile else f"{OUTPUT_DIR}{suffix}") + SEED_LIST_SUFFIX
    if args.lessons_from and Path(args.lessons_from).resolve() == Path(output_dir).resolve():
        parser.error("--lessons-from must differ from the output directory: the run would archive its own source")
    refuse_overwrite(output_dir, OUTPUT_PREFIX, args.overwrite)
    require_server(PROVIDER)

    run_experiment(
        n_days=args.days,
        output_dir=output_dir,
        tracker_path=None if args.no_tracker else TRACKER_PATH,
        max_workers=MAX_WORKERS if args.max_workers is None else args.max_workers,
        over_vent_floor=args.over_vent_floor,
        sensor_sigma=args.sensor_sigma,
        reflector_true_co2=args.reflector_true_co2,
        stress_profile=args.stress_profile,
        lessons_from=args.lessons_from,
        model=args.model,
        cell=args.cell,
        day_offset=args.day_offset,
        max_lessons=args.max_lessons,
        min_support=args.min_support,
        loop_fixes=loop_fixes,
    )


if __name__ == "__main__":
    main()
