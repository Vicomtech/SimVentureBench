"""Command line of SimVentureBench.

Evaluate a controller:

    simventurebench evaluate FILE.py:CLASS [--days N] [--day-set vN] [--sensor-noise S]
                    [--stress-profile P] [--target T] [--compare NAMES | --compare paper] [--save DIR]
                    [--all-columns]
                                              score a controller beside the paper's baselines
    simventurebench list                      arms and experiments: classes, runners, runs of record

Reproduce the paper:

    simventurebench fetch-data [--validation] download the data deposit (or the validation datasets)
    simventurebench run TARGET [--day-set vN] [RUNNER OPTIONS]
                                              run one arm or experiment; other options go to its runner
    simventurebench reproduce                 rebuild every table, figure and report of the paper
    simventurebench rerun --tier 1 [--family F] [--match TEXT] [--dry-run]
                                              re-run deposited runs with the commands of runs_manifest.csv
    simventurebench verify [--runs] [--strict]
                                              compare them (and re-runs) with the published outputs

Run from the repository root, or set SVB_HOME (see simventurebench.paths).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd

import simventurebench as svb
from simventurebench import arms, fetch, paths
from simventurebench.benchmark import RUN_FILE
from simventurebench.comparison import ALWAYS, BASELINES, paper_mode_problem
from simventurebench.fetch import sha256
from simventurebench.protocol.stress_profiles import PROFILES

LOG = logging.getLogger("simventurebench")

#: The commands as the help groups them: group -> {command: one-line summary}.
COMMAND_GROUPS: dict[str, dict[str, str]] = {
    "Evaluate a controller": {
        "evaluate": "score a controller from a Python file beside the baselines",
        "list": "arms and experiments: classes, runners, runs of record",
    },
    "Reproduce the paper": {
        "fetch-data": "download the data deposit, or the validation datasets",
        "run": "run one arm or experiment with its runner's options",
        "reproduce": "rebuild every table, figure and report of the paper",
        "rerun": "re-run deposited runs with the commands of runs_manifest.csv",
        "verify": "compare outputs (--runs: run folders) with the published ones",
    },
}
SUMMARIES: dict[str, str] = {name: text for group in COMMAND_GROUPS.values() for name, text in group.items()}
#: The module that ``evaluate`` loads the controller's file as. Not ``__main__``, so that
#: the file's ``if __name__ == "__main__":`` block does not run.
CONTROLLER_MODULE = "simventurebench_controller_file"
#: Printed under the table of ``evaluate``.
TABLE_NOTE = (
    "Means per room-day. gap_vs_pid_derived [percentage points] and its p-values: the time above the\n"
    "limit against PID-Derived in the meeting rooms, Wilcoxon signed-rank test (p_holm: Holm-corrected).")
#: The columns ``evaluate`` prints unless asked for all: the README's table and what each arm sees.
MAIN_COLUMNS: tuple[str, ...] = ("pct_time_above_limit", "air_vol_m3", "energy_kwh", "pct_at_target",
                                 "gap_vs_pid_derived", "p_holm", "information")
ALL_COLUMNS_HINT = "--all-columns adds each mean's 95 % interval (_ci95), the uncorrected p and the rest."
CI_NOTE = "_ci95: the half-width of each mean's 95 % interval over days."

DAY_SETS: tuple[str, ...] = ("v1", "v2", "v3", "v4", "v5")
CLASSICAL_RUNNER = "simventurebench.runners.classical"

#: Experiments other than the arms: name -> runner module.
EXPERIMENTS: dict[str, str] = {
    "occupancy-forecast": "simventurebench.sim.generate_occupancy",
    "pid-gain-grid": "simventurebench.runners.pid_grid",
    "pid-derived-gains": "simventurebench.runners.pid_simc",
    "pid-per-room": "simventurebench.runners.pid_per_room",
    "train-rl": "simventurebench.runners.train_rl",
    "reflection-test": "simventurebench.runners.ablation",
    "validate-aalto": "simventurebench.runners.validate_aalto",
    "validate-aalborg": "simventurebench.runners.validate_aalborg",
    "serving-latency": "simventurebench.runners.serving_bench",
}


@dataclass(frozen=True)
class Step:
    """One step of ``reproduce``: a module run with arguments, its output kept as a report."""

    name: str
    module: str
    args: tuple[str, ...] = ()


def pipeline() -> tuple[Step, ...]:
    """Tier 0 in dependency order: the main table and the ablation's scores first, then the
    figures (Fig. S3 reads the ablation's scores), then the supplement (it reads Table 3)."""
    analysis = "simventurebench.analysis"
    return (
        Step("main_table", f"{analysis}.main_table"),
        Step("score_ablation", f"{analysis}.score_ablation"),
        Step("figures", f"{analysis}.figures"),
        Step("supplement", f"{analysis}.supplement"),
        Step("day_sets", f"{analysis}.day_sets"),
        Step("controls", f"{analysis}.controls"),
        Step("energy", f"{analysis}.energy"),
    )


def in_results_tree(arg: str) -> str:
    """``results/x`` or ``--option=results/x`` with the path moved to where SVB_RESULTS puts it."""
    option, equals, value = arg.rpartition("=") if arg.startswith("--") else ("", "", arg)
    if value.startswith("results/"):
        value = str(paths.RESULTS / value[len("results/"):])
    return f"{option}{equals}{value}"


def runner_command(target: str, passthrough: list[str]) -> list[str]:
    """The ``python -m`` command that runs ``target`` with the runner's own options.

    An option value that starts with ``results/`` (as in runs_manifest.csv) names a path in
    the results tree, wherever SVB_RESULTS puts it. The day set reaches the runner through
    :func:`child_env`; every runner adds its suffix to its default folder itself.

    Raises:
        SystemExit: If ``target`` is neither an arm nor an experiment.
    """
    passthrough = [in_results_tree(arg) for arg in passthrough]
    if target in EXPERIMENTS:
        return [sys.executable, "-m", EXPERIMENTS[target], *passthrough]
    if target not in arms.ARMS:
        raise SystemExit(f"unknown target {target!r}; see 'simventurebench list'")
    if target == "pid_per_room":
        return [sys.executable, "-m", EXPERIMENTS["pid-per-room"], *passthrough]
    if target in arms.RUNNER:
        return [sys.executable, "-m", arms.RUNNER[target], *passthrough]
    return [sys.executable, "-m", CLASSICAL_RUNNER, "--arm", target, *passthrough]


def child_env(day_set: str) -> dict[str, str]:
    """The environment of a runner: the day set's seed list, nothing inherited about it."""
    env = {key: value for key, value in os.environ.items() if key != "SVB_SEED_LIST"}
    if day_set != "v1":
        env["SVB_SEED_LIST"] = f"{day_set}-100d"
    return env


def cmd_list(_: argparse.Namespace) -> int:
    print(f"{'arm':<18}{'label':<18}{'class':<17}{'runner':<15}run of record (under results/)")
    for key, arm in arms.ARMS.items():
        module = arms.RUNNER.get(key) or (EXPERIMENTS["pid-per-room"] if key == "pid_per_room"
                                          else CLASSICAL_RUNNER)
        runner = module.rsplit(".", 1)[-1]
        record = arm.folder or (f"{arm.replicates[0]} ... ({len(arm.replicates)} pooled)"
                                if arm.replicates else "selected from the PID grid")
        print(f"{key:<18}{arm.label:<18}{arms.LIBRARY_CLASS.get(key, '-'):<17}{runner:<15}{record}")
    print("\nclass: in simventurebench.baselines; the LLM arms run in their runners only")
    print(f"\n{'experiment':<22}runner")
    for name, module in EXPERIMENTS.items():
        print(f"{name:<22}{module}")
    return 0


def cmd_run(args: argparse.Namespace, passthrough: list[str]) -> int:
    if args.target is None:  # "run --help" (help goes to the runner only once a target is given)
        args.print_run_help()
        return 0 if {"-h", "--help"} & set(passthrough) else 2
    command = runner_command(args.target, passthrough)
    LOG.info("%s", " ".join(command[1:]))
    return subprocess.run(command, env=child_env(args.day_set)).returncode


def load_controller(spec: str) -> Callable[[svb.RoomInfo], Any]:
    """The class named by ``FILE.py:CLASS``, or any function there that takes the room.

    Raises:
        SystemExit: If ``spec`` is not ``FILE.py:NAME``, the file is missing, or it
            defines no such class.
    """
    file_name, colon, name = spec.rpartition(":")
    if not colon or not file_name.endswith(".py") or not name.isidentifier():
        raise SystemExit(f"expected FILE.py:CLASS, got {spec!r}")
    path = Path(file_name)
    if not path.is_file():
        raise SystemExit(f"{path} not found")
    module_spec = importlib.util.spec_from_file_location(CONTROLLER_MODULE, path)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[CONTROLLER_MODULE] = module  # as importlib's recipe does: dataclasses need it
    module_spec.loader.exec_module(module)
    factory = getattr(module, name, None)
    if not callable(factory):
        raise SystemExit(f"{path} defines no class {name!r}")
    return factory


def baselines_to_compare(value: str) -> list[str] | str:
    """``--compare`` as :func:`simventurebench.compare` takes it: "paper" or baseline names.

    Raises:
        SystemExit: If it names an unknown baseline; checked before the run, not after it.
    """
    if value == "paper":
        return value
    names = [name.strip() for name in value.split(",") if name.strip()]
    unknown = [name for name in names if name not in BASELINES]
    if unknown:
        raise SystemExit(f"unknown baselines {unknown}; choose from {', '.join(BASELINES)}, or 'paper'")
    return names


def cmd_evaluate(args: argparse.Namespace) -> int:
    try:
        scenario = svb.Scenario(days=args.days, day_set=args.day_set, target_ppm=args.target,
                                sensor_noise_ppm=args.sensor_noise, stress_profile=args.stress_profile)
    except ValueError as error:
        raise SystemExit(f"evaluate: {error}") from None
    against = baselines_to_compare(args.compare)
    if against == "paper" and (problem := paper_mode_problem(scenario)):
        raise SystemExit(f"compare: {problem}")
    if args.save and (args.save / RUN_FILE).exists() and not args.overwrite:
        raise SystemExit(f"evaluate: {args.save} already holds a run; save elsewhere, or pass --overwrite")
    factory = load_controller(args.controller)
    LOG.info("running %s: %d day(s) of day set %s", args.controller, scenario.days, scenario.day_set)
    result = svb.run(factory, scenario)
    if args.save:
        LOG.info("saved in %s", result.save(args.save, overwrite=args.overwrite))
    LOG.info("comparing with %s", "the paper's main table" if against == "paper"
             else ", ".join(dict.fromkeys([*against, *ALWAYS])))
    try:
        table = svb.compare(result, against)
    except ValueError as error:
        raise SystemExit(f"compare: {error}") from None
    if args.all_columns:
        with pd.option_context("display.width", shutil.get_terminal_size().columns, "display.max_columns", None,
                               "display.precision", 3):
            print(table)
    else:
        print(table[list(MAIN_COLUMNS)].round(3).to_string())
    print(f"\n{TABLE_NOTE}")
    print(CI_NOTE if args.all_columns else ALL_COLUMNS_HINT)
    return 0


#: A Python warning: a header naming the file that raised it, then the quoted source line.
WARNING_HEADER = re.compile(r"^\S.*:\d+: \w*Warning: ")
#: Notices that a library prints only on its first run on a machine.
FIRST_RUN_NOTICES: tuple[str, ...] = ("Matplotlib is building the font cache",)


def report_text(output: str) -> tuple[str, str]:
    """A step's output as its report and the lines left out of it.

    The report must be the same on every machine, so that ``verify`` can compare it: the
    project's paths become ``results``, ``outputs`` and ``.``, and warnings and first-run
    notices, which name local files or appear once, are left out.
    """
    kept, left_out, after_warning = [], [], False
    for line in output.splitlines(keepends=True):
        warning = bool(WARNING_HEADER.match(line))
        machine = warning or line.startswith(FIRST_RUN_NOTICES) or (after_warning and line.startswith("  "))
        (left_out if machine else kept).append(line)
        after_warning = warning
    text = "".join(kept)
    for root, name in ((paths.RESULTS, "results"), (paths.OUTPUTS, "outputs"), (paths.ROOT, ".")):
        text = text.replace(str(root), name)
    return text, "".join(left_out)


def cmd_reproduce(_: argparse.Namespace) -> int:
    paths.REPORTS.mkdir(parents=True, exist_ok=True)
    for step in pipeline():
        report = paths.REPORTS / f"{step.name}.txt"
        result = subprocess.run([sys.executable, "-m", step.module, *step.args], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, encoding="utf-8",
                                env={**child_env("v1"), "PYTHONIOENCODING": "utf-8"})
        text, left_out = report_text(result.stdout)
        report.write_text(text, encoding="utf-8")
        if left_out:
            LOG.warning("%s: left out of the report, as it depends on the machine:\n%s", step.name, left_out.rstrip())
        if result.returncode:
            LOG.error("%-28s FAILED (exit %d); see %s", step.name, result.returncode, report)
            return result.returncode
        LOG.info("%-28s ok", step.name)
    LOG.info("outputs in %s; check them with 'simventurebench verify'", paths.OUTPUTS)
    return 0


#: JSON fields that record when, where or from which commit a file was written. A re-run
#: changes them without changing a result, so JSON files are compared without them.
VOLATILE_JSON_KEYS: frozenset[str] = frozenset(
    {"code_version", "run_dir", "commit", "elapsed_s", "steps_per_s", "date", "created", "timestamp",
     "generated"})


def _without_volatile(value: object) -> object:
    if isinstance(value, dict):
        return {k: _without_volatile(v) for k, v in value.items() if k not in VOLATILE_JSON_KEYS}
    if isinstance(value, list):
        return [_without_volatile(v) for v in value]
    return value


def digest(path: Path) -> str:
    """SHA-256 of a file's content; for JSON, of its canonical form without VOLATILE_JSON_KEYS."""
    if path.suffix == ".json":
        canonical = json.dumps(_without_volatile(json.loads(path.read_text())), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()
    return sha256(path)


def read_manifest(manifest: Path, root: Path) -> dict[Path, str]:
    """``<sha256>  <relative path>`` lines -> {absolute path: digest}.

    Names starting with ``results/`` or ``outputs/`` resolve to those trees wherever
    SVB_RESULTS and SVB_OUTPUTS put them; other names resolve under ``root``.
    """
    trees = {"results": paths.RESULTS, "outputs": paths.OUTPUTS}
    entries = {}
    for line in manifest.read_text().splitlines():
        if line.strip():
            digest, name = line.split("  ", 1)
            top, _, rest = name.partition("/")
            entries[trees[top] / rest if top in trees and rest else root / name] = digest
    return entries


def compare(expected: dict[Path, str], strict: bool) -> tuple[int, int, int, int]:
    """Count (identical, figures differing, other files differing, missing) files.

    A figure's bytes depend on the matplotlib version, so outside ``strict`` a figure that
    differs is reported but does not fail the check; every other file must match.
    """
    same = figures = differ = missing = 0
    for path, expected_digest in sorted(expected.items()):
        if not path.exists():
            missing += 1
            LOG.warning("missing   %s", path)
        elif digest(path) == expected_digest:
            same += 1
        elif path.suffix in (".pdf", ".png") and not strict:
            figures += 1
            LOG.warning("figure bytes differ (another matplotlib version?): %s", path)
        else:
            differ += 1
            LOG.error("differs   %s", path)
    return same, figures, differ, missing


def cmd_verify(args: argparse.Namespace) -> int:
    expected = read_manifest(Path(__file__).with_name("expected_outputs.sha256"), paths.ROOT)
    if args.runs:
        manifest = paths.RESULTS / "MANIFEST.sha256"
        if not manifest.exists():
            raise SystemExit(f"{manifest} not found: fetch the data deposit first")
        expected = read_manifest(manifest, paths.RESULTS)
    same, figures, differ, missing = compare(expected, args.strict)
    LOG.info("%d identical, %d figures differ in bytes only, %d differ, %d missing",
             same, figures, differ, missing)
    return 1 if differ or missing else 0


#: Runners that refuse to overwrite a saved run. A Tier 1 control made with them (the
#: tuner with random or coded proposals, LLM-Rules' default table) calls no model and
#: repeats exactly, so its re-run may overwrite; an LLM run of record never is.
OVERWRITE_GUARDED: tuple[str, ...] = ("llm_tuner", "llm_rules", "llm_lessons", "llm_step")


def manifest_rows() -> list[dict[str, str]]:
    with open(Path(__file__).with_name("runs_manifest.csv"), newline="") as handle:
        return list(csv.DictReader(handle))


def rerun_commands(rows: list[dict[str, str]], tier: int, family: str | None, match: str | None) -> list[list[str]]:
    """The distinct ``run`` commands of the selected manifest rows, in manifest order."""
    commands: list[list[str]] = []
    for row in rows:
        if int(row["tier"]) != tier or (family and row["family"] != family) or (match and match not in row["folder"]):
            continue
        if tier == 1 and not row["repeats_exactly"].startswith("yes"):  # Tier 1 is checked byte for byte
            LOG.warning("skipped %s: %s", row["folder"], row["note"])
            continue
        for part in filter(None, (p.strip() for p in row["command"].split("&&"))):
            argv = shlex.split(part)[1:]
            if tier == 1 and len(argv) > 1 and argv[1] in OVERWRITE_GUARDED:
                argv.append("--overwrite")
            if argv not in commands:
                commands.append(argv)
    return commands


def cmd_rerun(args: argparse.Namespace) -> int:
    commands = rerun_commands(manifest_rows(), args.tier, args.family, args.match)
    LOG.info("%d command(s) for tier %d", len(commands), args.tier)
    failed = 0
    for argv in commands:
        LOG.info("simventurebench %s", " ".join(argv))
        if args.dry_run:
            continue
        try:
            code = main(argv)
        except SystemExit as stop:  # a bad row must not end the whole re-run
            if isinstance(stop.code, str):
                LOG.error("%s", stop.code)
            code = stop.code if isinstance(stop.code, int) or stop.code is None else 1
        failed += bool(code)
    if failed:
        LOG.error("%d command(s) failed", failed)
    elif not args.dry_run:
        LOG.info("done; compare with the deposit: simventurebench verify --runs")
    return 1 if failed else 0


def cmd_fetch_data(args: argparse.Namespace) -> int:
    if args.validation:
        if args.local or args.record != fetch.DEPOSIT_RECORD or args.sandbox or args.force:
            raise SystemExit("--from, --record, --sandbox and --force apply to the deposit; "
                             "--validation downloads from the datasets' own Zenodo records")
        fetch.fetch_validation()
    else:
        fetch.fetch_deposit(args.record, args.sandbox, args.local, args.force)
    return 0


def grouped_commands() -> str:
    """The commands under the headings of :data:`COMMAND_GROUPS`, for the main help."""
    width = max(map(len, SUMMARIES)) + 2
    blocks = []
    for group, commands in COMMAND_GROUPS.items():
        lines = [f"  {name:<{width}}{text}" for name, text in commands.items()]
        blocks.append("\n".join([f"{group}:", *lines]))
    return "\n\n".join(blocks)


def add_evaluate(commands: argparse._SubParsersAction) -> None:
    """The ``evaluate`` command; its defaults are those of :class:`simventurebench.Scenario`."""
    default = svb.Scenario()
    evaluate = commands.add_parser("evaluate", description=SUMMARIES["evaluate"])
    evaluate.add_argument("controller", metavar="FILE.py:CLASS",
                          help="the controller's class, or a function that takes the room and returns a controller")
    evaluate.add_argument("--days", type=int, default=default.days, metavar="N",
                          help="days from the start of the day set (default: %(default)s)")
    evaluate.add_argument("--day-set", choices=DAY_SETS, default=default.day_set,
                          help="v1 = the protocol's days (default), v2-v5 = the further sets")
    evaluate.add_argument("--sensor-noise", "--sensor-sigma", type=float, default=default.sensor_noise_ppm,
                          metavar="PPM", help="standard deviation of the sensor's noise (default: %(default)s)")
    evaluate.add_argument("--stress-profile", choices=PROFILES, default=None, metavar="PROFILE",
                          help="forced into every room in place of the seeded occupants; needs --days 1. "
                               f"One of {', '.join(PROFILES)}")
    evaluate.add_argument("--target", "--co2-target", type=float, default=default.target_ppm, metavar="PPM",
                          help="the operating target every controller is told (default: %(default)s)")
    evaluate.add_argument("--compare", default="", metavar="NAMES",
                          help='baselines by their paper names, e.g. "Linear-DCV,MPC-Forecast"; PID-Derived '
                               'and Occupancy-Aware are always added. Or "paper": every arm of the main '
                               "table, which needs fetch-data and the protocol's days and settings")
    evaluate.add_argument("--save", type=Path, default=None, metavar="DIR",
                          help="also save the run in DIR, in the paper's file layout")
    evaluate.add_argument("--overwrite", action="store_true", help="replace a run already saved in DIR")
    evaluate.add_argument("--all-columns", action="store_true",
                          help="print every column of compare, not only the main ones")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="simventurebench", usage="%(prog)s [-h] COMMAND ...",
        description=f"{__doc__.splitlines()[0]}\n\n{grouped_commands()}",
        epilog="Reproducing the paper: run from the repository root, or set SVB_HOME (see simventurebench.paths).",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    # The description lists the commands in their groups; SUPPRESS keeps argparse's flat list out.
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND", help=argparse.SUPPRESS,
                                     prog=parser.prog)
    add_evaluate(commands)
    commands.add_parser("list", description=SUMMARIES["list"])
    fetch_data = commands.add_parser("fetch-data", description="download the data deposit into results/ "
                                     "(with --validation: the plant-validation datasets instead)")
    fetch_data.add_argument("--validation", action="store_true",
                            help="the public Aalto and Aalborg datasets (~90 MB) into validation_data/")
    fetch_data.add_argument("--from", dest="local", type=Path, default=None,
                            help="a directory holding the deposit's files, instead of downloading them")
    fetch_data.add_argument("--record", type=int, default=fetch.DEPOSIT_RECORD,
                            help="Zenodo record of the deposit (default: the published one)")
    fetch_data.add_argument("--sandbox", action="store_true", help="the record is on sandbox.zenodo.org")
    fetch_data.add_argument("--force", action="store_true", help="extract again over a fetched deposit")
    # add_help=False: "run TARGET --help" reaches the runner, which lists the options it takes.
    run = commands.add_parser("run", add_help=False,
                              description="Run one arm or experiment. Options other than --day-set go to its "
                                          "runner; 'simventurebench run TARGET --help' lists them, and "
                                          "'simventurebench list' lists the targets.")
    run.add_argument("target", nargs="?", help="an arm key or an experiment name (see 'list')")
    run.set_defaults(print_run_help=run.print_help)
    run.add_argument("--day-set", choices=DAY_SETS, default="v1",
                     help="the 100 days to run on: v1 = the protocol's, v2-v5 = the further sets")
    commands.add_parser("reproduce", description=SUMMARIES["reproduce"])
    rerun = commands.add_parser("rerun", description=SUMMARIES["rerun"])
    rerun.add_argument("--tier", type=int, choices=(1, 2), required=True,
                       help="1: CPU, repeats exactly; 2: local LLM (LM Studio)")
    rerun.add_argument("--family", default=None, help="only this family (column of runs_manifest.csv)")
    rerun.add_argument("--match", default=None, help="only folders whose name contains this text")
    rerun.add_argument("--dry-run", action="store_true", help="list the commands without running them")
    verify = commands.add_parser("verify", description=SUMMARIES["verify"])
    verify.add_argument("--runs", action="store_true", help="check results/ against the deposit's MANIFEST.sha256")
    verify.add_argument("--strict", action="store_true", help="also require byte-identical figures")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point of the ``simventurebench`` command."""
    # INFO for the command line's own loggers only: the simulator logs every occupant's
    # event to the root logger at INFO.
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    for logger in (LOG, fetch.LOG):
        logger.setLevel(logging.INFO)
    args, passthrough = build_parser().parse_known_args(argv)
    if passthrough and args.command != "run":
        raise SystemExit(f"unrecognised arguments: {' '.join(passthrough)}")
    handlers = {"evaluate": cmd_evaluate, "list": cmd_list, "fetch-data": cmd_fetch_data,
                "reproduce": cmd_reproduce, "rerun": cmd_rerun, "verify": cmd_verify}
    if args.command == "run":
        return cmd_run(args, passthrough)
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
