"""Tests for the classical runner's scenario flags (plant, outdoor CO2, MPC) and the tuner runner's command line.

The August runs of these legs were driven by one-off patch scripts, and the first
outdoor-CO2 attempt moved only one of the three constants involved. These tests
pin the plumbing: plant overrides reach archABM and the day-start CO2, controller
assumptions reach every arm that reads them, and every axis names its run.

Run from the repo root::

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


import numpy as np  # noqa: E402
from install_groups import needs  # noqa: E402

import simventurebench.runners.classical as runner  # noqa: E402
from simventurebench import paths  # noqa: E402
from simventurebench.analysis.logger import refuse_overwrite, saved_run  # noqa: E402
from simventurebench.controllers.mpc_controller import MPCController  # noqa: E402
from simventurebench.sim.simulator import BuildingSimulator, plant_config  # noqa: E402
from simventurebench.protocol.ventilation import CO2_OPERATING_TARGET, CO2_OUTDOOR_PPM, CO2_PER_PERSON_LS  # noqa: E402

ROOM = 1
DRIFTED_OUTDOOR_PPM = 500.0
INFORMED_TARGET_PPM = 1085.0
OVERRIDES = ("PLANT_OUTDOOR_PPM", "PLANT_GENERATION_LH", "CONTROLLER_OUTDOOR_PPM",
             "MPC_RHO", "MPC_HORIZON", "MPC_TRUE_OCCUPANCY", "RL_REPLICATE", "_OCC_CACHE")


class RunnerOverrideCase(unittest.TestCase):
    """Restores the runner's module-level overrides after each test."""

    def setUp(self):
        saved = {name: getattr(runner, name) for name in OVERRIDES}
        self.addCleanup(lambda: [setattr(runner, n, v) for n, v in saved.items()])


class TestPlantOverrides(unittest.TestCase):

    def colorado(self, config):
        return config["options"]["model_parameters"]["Colorado"]

    def test_defaults_leave_config_untouched(self):
        self.assertIs(plant_config(), runner.CONFIG)

    def test_nominal_generation_reproduces_configured_emission(self):
        config = plant_config(generation_lh=CO2_PER_PERSON_LS * 3600.0)
        self.assertAlmostEqual(self.colorado(config)["CO2_emission_person"], 0.005, places=12)

    def test_outdoor_override_reaches_plant_and_day_start(self):
        config = plant_config(outdoor_ppm=DRIFTED_OUTDOOR_PPM)
        self.assertEqual(self.colorado(config)["CO2_background"], DRIFTED_OUTDOOR_PPM)
        sim = BuildingSimulator(config=config, rooms=[ROOM], timestep=10)
        sim.reset()
        self.assertEqual(sim.co2[ROOM], DRIFTED_OUTDOOR_PPM)
        self.assertEqual(sim.next_day()[ROOM].co2, DRIFTED_OUTDOOR_PPM)

    def test_default_config_still_starts_at_outdoor_constant(self):
        sim = BuildingSimulator(rooms=[ROOM], timestep=10)
        sim.reset()
        self.assertEqual(sim.co2[ROOM], CO2_OUTDOOR_PPM)


class TestControllerOutdoor(RunnerOverrideCase):

    def build(self, arm):
        sim = BuildingSimulator(rooms=[ROOM], timestep=10)
        sim.reset()
        return runner.ARMS[arm].build(ROOM, sim, INFORMED_TARGET_PPM)

    def test_every_outdoor_reading_arm_receives_the_assumption(self):
        runner.CONTROLLER_OUTDOOR_PPM = DRIFTED_OUTDOOR_PPM
        self.assertEqual(self.build("p_only").co2_off, DRIFTED_OUTDOOR_PPM)
        self.assertEqual(self.build("linear_dcv").co2_min, DRIFTED_OUTDOOR_PPM)
        self.assertEqual(self.build("vent_reset").co2_outdoor, DRIFTED_OUTDOOR_PPM)
        self.assertEqual(self.build("occupancy_aware").co2_outdoor, DRIFTED_OUTDOOR_PPM)
        expected_kp = -1.0 / ((INFORMED_TARGET_PPM - DRIFTED_OUTDOOR_PPM) * (runner.TIMESTEP / 60.0))
        self.assertAlmostEqual(self.build("pid_derived").kp, expected_kp, places=12)

    @needs("mpc")
    def test_mpc_receives_the_assumption(self):
        runner.CONTROLLER_OUTDOOR_PPM = DRIFTED_OUTDOOR_PPM
        runner._OCC_CACHE = {ROOM: np.zeros(1440)}  # MPC's forecast is irrelevant here; the deposit may be absent
        self.assertEqual(self.build("mpc_forecast")._co2_outdoor, DRIFTED_OUTDOOR_PPM)

    def test_pid_gain_default_unchanged(self):
        expected_kp = -1.0 / ((CO2_OPERATING_TARGET - CO2_OUTDOOR_PPM) * (runner.TIMESTEP / 60.0))
        self.assertAlmostEqual(runner._pid_global(CO2_OPERATING_TARGET).kp, expected_kp, places=12)


@needs("mpc")
class TestMPCTrueOccupancy(unittest.TestCase):

    def test_true_occupancy_replaces_empty_forecast(self):
        near_target = CO2_OPERATING_TARGET - 50.0
        vent = {}
        for people in (None, 20):
            mpc = MPCController(ROOM, volume=100.0, occ_profile=np.zeros(1440), discretise=False)
            mpc.reset(near_target)
            vent[people] = mpc(near_target, 600, people)
        self.assertGreater(vent[20], vent[None] + 0.5)


class TestRunSuffix(RunnerOverrideCase):

    def test_defaults_add_no_suffix(self):
        self.assertEqual(runner.run_suffix(CO2_OPERATING_TARGET, 0.0), "")

    def test_every_new_axis_names_the_run(self):
        runner.PLANT_GENERATION_LH = 22.66
        runner.PLANT_OUTDOOR_PPM = DRIFTED_OUTDOOR_PPM
        runner.CONTROLLER_OUTDOOR_PPM = DRIFTED_OUTDOOR_PPM
        runner.MPC_RHO = 10.0
        runner.MPC_HORIZON = 8
        runner.MPC_TRUE_OCCUPANCY = True
        self.assertEqual(runner.run_suffix(INFORMED_TARGET_PPM, 0.0),
                         "_target1085_gen22.66_out500_ctlout500_rho10_N8_realised_occupancy")

    def test_rl_replicate_names_the_run(self):
        runner.RL_REPLICATE = "policy2"
        self.assertEqual(runner.run_suffix(CO2_OPERATING_TARGET, 0.0), "_policy2")


@needs("llm")
class TestTunerCommandLine(unittest.TestCase):
    """A bare or mistyped invocation must not start over a saved run."""

    def test_flags_parse(self):
        import simventurebench.runners.llm_tuner as tuner_runner

        args = tuner_runner.parse_args(["--days", "2", "--output-dir", "somewhere", "--no-tracker"])
        self.assertEqual((args.days, args.output_dir, args.no_tracker, args.overwrite),
                         (2, "somewhere", True, False))

    def test_help_exits_without_running(self):
        import simventurebench.runners.llm_tuner as tuner_runner

        with self.assertRaises(SystemExit) as stop, contextlib.redirect_stdout(io.StringIO()):
            tuner_runner.parse_args(["--help"])
        self.assertEqual(stop.exception.code, 0)



class TestOverwriteGuard(unittest.TestCase):
    """LLM runs are not reproducible: no runner may start over a saved one unasked."""

    PREFIX = "llm_lessons_"

    def test_saved_run_is_detected_and_refused(self):
        with tempfile.TemporaryDirectory() as empty:
            self.assertIsNone(saved_run(empty, self.PREFIX))
            refuse_overwrite(empty, self.PREFIX, overwrite=False)
            saved = Path(empty) / f"{self.PREFIX}co2.csv"
            saved.touch()
            self.assertEqual(saved_run(empty, self.PREFIX), saved)
            with self.assertRaises(SystemExit) as stop:
                refuse_overwrite(empty, self.PREFIX, overwrite=False)
            self.assertIn("--overwrite", str(stop.exception.code))
            refuse_overwrite(empty, self.PREFIX, overwrite=True)

    def test_another_arm_in_the_same_folder_does_not_block(self):
        with tempfile.TemporaryDirectory() as shared:
            (Path(shared) / "llm_rules_co2.csv").touch()
            refuse_overwrite(shared, self.PREFIX, overwrite=False)


class TestClassicalRunLength(unittest.TestCase):
    """A classical run of another length never replaces the saved run in its default folder."""

    def test_shorter_run_over_a_saved_one_stops_before_simulating(self):
        with tempfile.TemporaryDirectory() as results, mock.patch.object(paths, "RESULTS", Path(results)):
            folder = Path(results) / runner.ARMS["linear_dcv"].subdir
            folder.mkdir()
            rows = "".join(f"{room},{day},415.0\n" for room in (1, 6) for day in range(3))
            (folder / "linear_dcv_co2.csv").write_text("room,day,10\n" + rows)
            self.assertEqual(runner.saved_days(folder / "linear_dcv_co2.csv"), 3)
            with self.assertRaises(SystemExit) as stop:
                runner.run_experiment("linear_dcv", n_days=2, tracker_path=None)
            self.assertIn("--output-dir", str(stop.exception.code))


if __name__ == "__main__":
    unittest.main()
