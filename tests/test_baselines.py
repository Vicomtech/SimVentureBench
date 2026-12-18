"""Tests for the baseline classes: each equals the classical runner's arm with the same setting.

Every case runs the baseline through ``svb.run`` and the arm through the runner for two
days, the runner's module settings patched to match, and compares the files byte for
byte. MPC-Forecast's runner reads the package's profiles here, so no deposit is needed;
the gate (tests/test_library_gate.py) checks those profiles against the deposit.

Run from the repo root::

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable
from unittest import mock

from install_groups import needs

import simventurebench as svb
from simventurebench import baselines as b
from simventurebench.runners import classical

TRACES = ("co2", "actions", "people")
N_DAYS = 2


def runner_files(arm: str, folder: str, settings: dict[str, Any], co2_target: float,
                 sensor_sigma: float) -> dict[str, bytes]:
    with mock.patch.multiple(classical, **settings), contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        classical.run_experiment(arm, n_days=N_DAYS, output_dir=folder, sensor_sigma=sensor_sigma,
                                 co2_target=co2_target, tracker_path=None)
    return {trace: (Path(folder) / f"{arm}_{trace}.csv").read_bytes() for trace in TRACES}


def library_files(factory: Callable, arm: str, folder: str, scenario: svb.Scenario) -> dict[str, bytes]:
    svb.run(factory, scenario, name=arm).save(folder)
    return {trace: (Path(folder) / f"{arm}_{trace}.csv").read_bytes() for trace in TRACES}


class BaselineCase(unittest.TestCase):

    def assert_same(self, arm: str, factory: Callable, settings: dict[str, Any] | None = None,
                    target_ppm: float = 1000.0, sensor_noise_ppm: float = 0.0, plant_outdoor_ppm: float = 415.0):
        settings = {"PLANT_OUTDOOR_PPM": plant_outdoor_ppm, **(settings or {})}
        scenario = svb.Scenario(days=N_DAYS, target_ppm=target_ppm, sensor_noise_ppm=sensor_noise_ppm,
                                plant_outdoor_ppm=plant_outdoor_ppm)
        with tempfile.TemporaryDirectory() as by_runner, tempfile.TemporaryDirectory() as by_library:
            expected = runner_files(arm, by_runner, settings, target_ppm, sensor_noise_ppm)
            self.assertEqual(library_files(factory, arm, by_library, scenario), expected)


class TestClassicalBaselines(BaselineCase):

    def test_paper_settings(self):
        for arm, factory in (("fixed_rate", b.FixedRate), ("p_only", b.POnly), ("linear_dcv", b.LinearDCV),
                             ("vent_reset", b.VentReset), ("pid_derived", b.PIDDerived),
                             ("occupancy_aware", b.OccupancyAware)):
            with self.subTest(arm=arm):
                self.assert_same(arm, factory)

    def test_settings_reach_the_controller(self):
        for arm, factory, settings in (
                ("fixed_rate", lambda r: b.FixedRate(r, scale=1.5), {"FIXED_RATE_SCALE": 1.5}),
                ("fixed_rate", lambda r: b.FixedRate(r, ach=2.0), {"FIXED_RATE_ACH": 2.0}),
                ("linear_dcv", lambda r: b.LinearDCV(r, n_steps=5), {"DCV_N_STEPS": 5}),
                ("p_only", lambda r: b.POnly(r, co2_outdoor=500.0), {"CONTROLLER_OUTDOOR_PPM": 500.0}),
                ("vent_reset", lambda r: b.VentReset(r, co2_outdoor=500.0), {"CONTROLLER_OUTDOOR_PPM": 500.0}),
                ("pid_derived", lambda r: b.PIDDerived(r, tau_i=80.0), {"PID_TAU_I": 80.0}),
                ("pid_derived", lambda r: b.PIDDerived(r, kp_magnitude=0.02), {"PID_KP": 0.02}),
                ("pid_derived", lambda r: b.PIDDerived(r, dead_band=50.0), {"PID_DEAD_BAND": 50.0}),
                ("pid_derived", lambda r: b.PIDDerived(r, limit_override=True), {"PID_LIMIT_OVERRIDE": True}),
                ("pid_derived", lambda r: b.PIDDerived(r, co2_outdoor=500.0), {"CONTROLLER_OUTDOOR_PPM": 500.0}),
                ("occupancy_aware", lambda r: b.OccupancyAware(r, co2_outdoor=500.0),
                 {"CONTROLLER_OUTDOOR_PPM": 500.0})):
            with self.subTest(arm=arm, settings=settings):
                self.assert_same(arm, factory, settings)

    def test_scenario_target_and_noise(self):
        self.assert_same("pid_derived", b.PIDDerived, target_ppm=915.0)
        self.assert_same("p_only", b.POnly, sensor_noise_ppm=75.0)

    def test_a_baseline_target_overrides_the_scenario(self):
        own = svb.run(lambda r: b.PIDDerived(r, target_ppm=915.0), svb.Scenario(days=N_DAYS))
        told = svb.run(b.PIDDerived, svb.Scenario(days=N_DAYS, target_ppm=915.0))
        self.assertTrue(own.co2.equals(told.co2))


class TestPIDPerRoom(unittest.TestCase):

    def test_each_room_uses_its_pick(self):
        picks = b._per_room_gains()
        self.assertEqual(sorted(picks), [1, 6, 9, 14])
        per_room = svb.run(b.PIDPerRoom, svb.Scenario(days=N_DAYS))
        for room, gains in picks.items():
            with self.subTest(room=room):
                alone = svb.run(lambda r: b.PIDPerRoom(r, gains=gains), svb.Scenario(days=N_DAYS, rooms=(room,)))
                self.assertTrue(alone.co2.equals(per_room.co2.loc[[room]]))


@needs("mpc")
class TestMPCForecast(BaselineCase):

    def setUp(self):
        self.profiles = {"_OCC_CACHE": b._mpc_profiles()}

    def test_settings(self):
        for factory, settings in (
                (b.MPCForecast, {}),
                (lambda r: b.MPCForecast(r, forecast="realised"), {"MPC_TRUE_OCCUPANCY": True}),
                (lambda r: b.MPCForecast(r, rho=10.0, horizon=8), {"MPC_RHO": 10.0, "MPC_HORIZON": 8})):
            with self.subTest(settings=settings):
                self.assert_same("mpc_forecast", factory, {**self.profiles, **settings})

    def test_day_start_on_a_changed_plant(self):
        self.assert_same("mpc_forecast", lambda r: b.MPCForecast(r, day_start_ppm=500.0), self.profiles,
                         plant_outdoor_ppm=500.0)

    def test_information_level_and_forecast_check(self):
        scenario = svb.Scenario(days=1, rooms=(6,))
        self.assertEqual(svb.run(lambda r: b.MPCForecast(r, forecast="realised"), scenario).information,
                         "sensor+occupancy")
        self.assertEqual(svb.run(b.MPCForecast, scenario).information, "sensor")
        with self.assertRaisesRegex(ValueError, "forecast must be one of"):
            svb.run(lambda r: b.MPCForecast(r, forecast="perfect"), scenario)


@needs("rl")
class TestRLPPO(BaselineCase):

    def test_shipped_policy(self):
        for policy in (1, 7):
            with self.subTest(policy=policy):
                path = str(b.RL_POLICIES / f"policy{policy}.zip")
                self.assert_same("rl_ppo", lambda r: b.RLPPO(r, policy=policy), {"RL_MODEL_PATH": path})

    def test_a_policy_by_path_and_the_range(self):
        path = b.RL_POLICIES / "policy3.zip"
        by_number = svb.run(lambda r: b.RLPPO(r, policy=3), svb.Scenario(days=1))
        by_path = svb.run(lambda r: b.RLPPO(r, policy=path), svb.Scenario(days=1))
        self.assertTrue(by_path.actions.equals(by_number.actions))
        with self.assertRaisesRegex(ValueError, "policy must be 1-10"):
            svb.run(lambda r: b.RLPPO(r, policy=11), svb.Scenario(days=1))


if __name__ == "__main__":
    unittest.main()
