"""The arm registry agrees with the runners, and the command line dispatches as documented."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from install_groups import needs

import simventurebench as svb
from simventurebench import arms, cli, paths
from simventurebench.comparison import BASELINES

#: The runs of record the paper reports. A change here changes what the paper's numbers
#: are computed from, so it must be deliberate.
RECORD_FOLDERS = {
    "llm_step": "llm_step",
    "llm_lessons": "llm_lessons",
    "llm_tuner": "llm_tuner",
    "llm_rules": "llm_rules",
}


class TestRegistry(unittest.TestCase):

    def test_classical_folders_are_the_runners(self):
        from simventurebench.runners.classical import ARMS as RUNNER_ARMS
        for key, spec in RUNNER_ARMS.items():
            if key == "rl_ppo":
                continue
            with self.subTest(arm=key):
                self.assertEqual(arms.ARMS[key].folder, spec.subdir)

    @needs("paper")
    def test_llm_runs_of_record(self):
        from simventurebench.analysis.main_table import LLM_ARMS
        self.assertEqual({key: path.name for key, (path, _) in LLM_ARMS.items()}, RECORD_FOLDERS)

    def test_orders_and_runners_name_known_arms(self):
        for key in (*arms.MAIN_TEXT_ORDER, *arms.SUPPLEMENT_ORDER, *arms.RUNNER):
            with self.subTest(arm=key):
                self.assertIn(key, arms.ARMS)
        for module in arms.RUNNER.values():
            with self.subTest(module=module):
                self.assertIsNotNone(importlib.util.find_spec(module))

    @needs("paper")
    def test_every_line_panel_tells_its_arms_apart(self):
        from simventurebench.analysis import figures
        panels = [series for _, series in figures.DAY_PANELS] + [figures.FIG_A_PER_STEP, figures.FIG_A_OVERNIGHT]
        for panel in panels:
            styles = [arms.ARMS[key].style for key in panel]
            with self.subTest(panel=panel):
                self.assertEqual(len({style.colour for style in styles}), len(panel))
                self.assertEqual(len({style.linestyle for style in styles}), len(panel))

    @needs("llm")
    def test_ablation_cells_are_the_cell_builders(self):
        from simventurebench.llm.ablation_cells import CELL_ORDER
        self.assertEqual(tuple(arms.ABLATION_CELLS), tuple(CELL_ORDER))

    def test_library_classes_are_the_baselines(self):
        built_by = {key: getattr(factories[0], "func", factories[0]).__name__ for key, factories in BASELINES.values()}
        self.assertEqual(arms.LIBRARY_CLASS, built_by)

    def test_every_listed_target_has_a_run_of_record(self):
        """So ``list`` has no target outside the paper to label."""
        commands = [shlex.split(part) for row in cli.manifest_rows() for part in row["command"].split("&&")]
        run_targets = {argv[2] for argv in commands if argv[1:2] == ["run"]}  # input rows have no command
        listed = set(cli.EXPERIMENTS) | set(arms.ARMS) - {"pid_per_room"}  # run as the pid-per-room experiment
        self.assertLessEqual(listed, run_targets)


#: A controller file for ``evaluate``: a dataclass under postponed annotations, which needs
#: its module registered, and a main block that must not run.
CONTROLLER_FILE = '''\
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Half:
    room: object

    def act(self, obs) -> float:
        return 2.0


if __name__ == "__main__":
    raise SystemExit("the main block ran")
'''


class TestEvaluate(unittest.TestCase):

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.file = self.folder / "half.py"
        self.file.write_text(CONTROLLER_FILE)

    def evaluate(self, *options: str) -> str:
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out, \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["evaluate", f"{self.file}:Half", *options]), 0)
        return out.getvalue()

    def test_loads_the_class_without_running_the_main_block(self):
        self.assertEqual(cli.load_controller(f"{self.file}:Half").__name__, "Half")

    def test_a_bad_controller_stops(self):
        for spec in (str(self.file), f"{self.file}:Missing", f"{self.file}:", f"{self.folder / 'no.py'}:Half"):
            with self.subTest(spec=spec), self.assertRaises(SystemExit):
                cli.load_controller(spec)

    def test_options_reach_the_run_and_the_table(self):
        saved = self.folder / "run"
        printed = self.evaluate("--days", "1", "--day-set", "v2", "--sensor-noise", "25", "--target", "915",
                                "--compare", "Fixed-Rate", "--save", str(saved))
        rows = [line.split()[0] for line in printed.splitlines()[1:5]]
        self.assertEqual(rows, ["Half", "Fixed-Rate", "PID-Derived", "Occupancy-Aware"])
        self.assertIn(cli.TABLE_NOTE, printed)
        result = svb.load(saved)
        self.assertEqual(result.name, "Half")
        self.assertEqual(result.scenario, svb.Scenario(days=1, day_set="v2", sensor_noise_ppm=25.0, target_ppm=915.0))

    def test_the_main_columns_by_default_every_column_when_asked(self):
        header = self.evaluate("--days", "1").splitlines()[0].split()
        self.assertEqual(header, list(cli.MAIN_COLUMNS))
        self.assertIn("air_vol_m3_ci95", self.evaluate("--days", "1", "--all-columns"))

    def test_a_folder_that_holds_a_run_stops_before_the_run(self):
        held = self.folder / "held"
        held.mkdir()
        (held / "run.json").write_text("{}")
        with mock.patch.object(svb, "run") as run, self.assertRaises(SystemExit):
            cli.main(["evaluate", f"{self.file}:Half", "--save", str(held)])
        run.assert_not_called()

    def test_the_runners_flag_names_work_too(self):
        parser = cli.build_parser()
        own = parser.parse_args(["evaluate", "x.py:C", "--sensor-noise", "25", "--target", "915"])
        runners = parser.parse_args(["evaluate", "x.py:C", "--sensor-sigma", "25", "--co2-target", "915"])
        self.assertEqual(vars(own), vars(runners))

    def test_baselines_and_scenario_are_checked_before_the_run(self):
        for options in (["--compare", "PID"], ["--stress-profile", "step-low"], ["--days", "0"],
                        ["--compare", "paper", "--days", "2"]):
            with self.subTest(options=options), mock.patch.object(svb, "run") as run, \
                    self.assertRaises(SystemExit):
                cli.main(["evaluate", f"{self.file}:Half", *options])
            run.assert_not_called()


class TestCommandLine(unittest.TestCase):

    def test_classical_arm_runs_in_the_classical_runner(self):
        command = cli.runner_command("pid_derived", ["--sensor-sigma", "25"])
        self.assertEqual(command[1:], ["-m", cli.CLASSICAL_RUNNER, "--arm", "pid_derived",
                                       "--sensor-sigma", "25"])

    @needs("llm")
    def test_llm_runners_suffix_their_own_folder_on_a_further_day_set(self):
        script = ("from simventurebench.runners import llm_rules, llm_tuner; "
                  "print(llm_rules.OUTPUT_DIR); print(llm_tuner.OUTPUT_DIR)")
        env = {**cli.child_env("v2"), "SVB_RESULTS": str(paths.RESULTS)}
        printed = subprocess.run([sys.executable, "-W", "ignore", "-c", script], env=env,
                                 capture_output=True, text=True, check=True).stdout.split()
        self.assertEqual([Path(p).name for p in printed[-2:]],
                         ["llm_rules_dayset2", "llm_tuner_dayset2"])
        self.assertNotIn("--output-dir", cli.runner_command("llm_rules", []))

    def test_results_paths_follow_the_results_tree(self):
        command = cli.runner_command("rl_ppo", ["--rl-model", "results/rl_policies/policy3/model.zip",
                                            "--output-dir=results/x"])
        self.assertEqual(command[-2:], [str(paths.RESULTS / "rl_policies" / "policy3" / "model.zip"),
                                        f"--output-dir={paths.RESULTS / 'x'}"])

    def test_unknown_target_stops(self):
        with self.assertRaises(SystemExit):
            cli.runner_command("pid_globle", [])

    def test_rerun_counts_a_failing_command_and_goes_on(self):
        rows = [{"tier": "1", "family": "x", "folder": name, "repeats_exactly": "yes",
                 "command": f"simventurebench run {name}", "note": ""} for name in ("nope_a", "nope_b")]
        args = argparse.Namespace(tier=1, family=None, match=None, dry_run=False)
        with mock.patch.object(cli, "manifest_rows", return_value=rows), \
                self.assertLogs("simventurebench", level="ERROR") as logs:
            self.assertEqual(cli.cmd_rerun(args), 1)
        self.assertIn("2 command(s) failed", logs.output[-1])

    def test_day_set_selects_the_seed_list_and_v1_clears_it(self):
        self.assertEqual(cli.child_env("v3")["SVB_SEED_LIST"], "v3-100d")
        self.assertNotIn("SVB_SEED_LIST", cli.child_env("v1"))

    def test_tier_1_reruns_only_what_repeats_byte_for_byte(self):
        commands = cli.rerun_commands(cli.manifest_rows(), 1, None, None)
        self.assertTrue(commands)
        self.assertFalse([argv for argv in commands if argv[1] == "train-rl"])

    def test_outputs_are_built_after_the_tables_they_read(self):
        order = [step.name for step in cli.pipeline()]
        scorers = [name for name in order if name.startswith("score_")]
        self.assertTrue(all(order.index(name) < order.index("figures") for name in scorers))
        self.assertLess(order.index("main_table"), order.index("figures"))
        self.assertLess(order.index("figures"), order.index("supplement"))

    def test_reports_keep_no_machine_dependent_lines(self):
        output = ("/site-packages/do_mpc/opcua/__init__.py:14: UserWarning: not available\n"
                  "  warnings.warn('not available')\n"
                  "Matplotlib is building the font cache; this may take a moment.\n"
                  f"wrote {paths.RESULTS / 'main_table_daily.csv'}\n"
                  "  indented result line\n")
        text, left_out = cli.report_text(output)
        self.assertEqual(text, "wrote results/main_table_daily.csv\n  indented result line\n")
        self.assertEqual(left_out.count("\n"), 3)

    def test_run_without_a_target_prints_its_help(self):
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            self.assertEqual(cli.main(["run", "--help"]), 0)
        self.assertIn("'simventurebench run TARGET --help' lists them", " ".join(out.getvalue().split()))
        with mock.patch("sys.stdout", new_callable=io.StringIO):
            self.assertEqual(cli.main(["run"]), 2)

    def test_help_lists_every_command_in_its_group(self):
        commands = next(action for action in cli.build_parser()._actions
                        if isinstance(action, argparse._SubParsersAction))
        self.assertEqual(set(commands.choices), set(cli.SUMMARIES))
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out, self.assertRaises(SystemExit):
            cli.main(["--help"])
        text = out.getvalue()
        starts = [text.index(f"{group}:\n") for group in cli.COMMAND_GROUPS] + [len(text)]
        for (group, names), start, end in zip(cli.COMMAND_GROUPS.items(), starts, starts[1:]):
            for name in names:
                with self.subTest(group=group, command=name):
                    self.assertIn(f"\n  {name} ", text[start:end])

    def test_list_names_each_arms_class(self):
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            cli.cmd_list(argparse.Namespace())
        lines = {line.split()[0]: line.split() for line in out.getvalue().splitlines() if line.strip()}
        self.assertEqual(lines["pid_derived"][2], "PIDDerived")
        self.assertEqual(lines["llm_step"][2], "-")


if __name__ == "__main__":
    unittest.main()
