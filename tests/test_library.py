"""Tests for the library layer: Scenario, the controller interface and svb.run.

The loop-equivalence tests run the same arm through the classical runner's day loop and
the library's for two days, and compare the files byte for byte. They need no deposit.

Run from the repo root::

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import contextlib
import io
import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import simventurebench as svb
from simventurebench.analysis.kpi import ROOM_VOLUMES, compute_daily_kpis
from simventurebench.analysis.logger import ExperimentLogger
from simventurebench.protocol.config import ROOMS
from simventurebench.protocol.sensor_noise import NIGHTLY_NOISE_SEED, NoisySensor
from simventurebench.runners import classical

from arm_adapter import REFERENCE_ARM, arm
from install_groups import needs

TWO_DAYS = svb.Scenario(days=2)
ONE_ROOM_ONE_DAY = svb.Scenario(days=1, rooms=(6,))
TRACES = ("co2", "actions", "people")
WORKING_MINUTES = list(range(480, 1021, 10))


def saved_bytes(folder: str | Path, prefix: str) -> dict[str, bytes]:
    return {trace: (Path(folder) / f"{prefix}_{trace}.csv").read_bytes() for trace in TRACES}


class Constant:
    def __init__(self, room: svb.RoomInfo, rate: object = 1.0) -> None:
        self.rate = rate

    def act(self, obs: svb.Observation) -> object:
        return self.rate


class Recorder:
    """Keeps every observation and day record it is given."""

    def __init__(self, room: svb.RoomInfo, information: str = "sensor") -> None:
        self.information = information
        self.observations: list[svb.Observation] = []
        self.days: list[svb.DayRecord] = []

    def act(self, obs: svb.Observation) -> float:
        self.observations.append(obs)
        return 1.0

    def end_of_day(self, day: svb.DayRecord) -> None:
        self.days.append(day)


def recorded_run(scenario: svb.Scenario, information: str = "sensor") -> tuple[svb.Result, dict[int, Recorder]]:
    recorders: dict[int, Recorder] = {}

    def build(room: svb.RoomInfo) -> Recorder:
        recorders[room.room] = Recorder(room, information)
        return recorders[room.room]

    return svb.run(build, scenario), recorders


class TestScenario(unittest.TestCase):

    def test_defaults_are_the_protocol(self):
        scenario = svb.Scenario()
        self.assertEqual((scenario.days, scenario.rooms, scenario.target_ppm), (100, (1, 6, 9, 14), 1000.0))
        self.assertTrue(scenario.is_protocol)
        self.assertTrue(svb.Scenario(day_set="v2").is_protocol)

    def test_departures_leave_the_protocol(self):
        for changed in (dict(days=2), dict(rooms=(6, 9)), dict(target_ppm=915.0), dict(sensor_noise_ppm=75.0),
                        dict(plant_outdoor_ppm=500.0), dict(plant_generation_lh=22.66),
                        dict(days=1, stress_profile="step-high")):
            with self.subTest(**changed):
                self.assertFalse(svb.Scenario(**changed).is_protocol)

    def test_rooms_are_kept_in_ascending_order(self):
        self.assertEqual(svb.Scenario(rooms=[9, 6]).rooms, (6, 9))

    def test_invalid_fields_are_refused(self):
        for bad in (dict(days=0), dict(days=101), dict(days=2.0), dict(day_set="v6"), dict(rooms=()),
                    dict(rooms=(2,)), dict(rooms=(6, 6)), dict(target_ppm=400.0), dict(target_ppm=math.nan),
                    dict(sensor_noise_ppm=-1.0), dict(stress_profile="step-high"),
                    dict(days=1, stress_profile="ramp"), dict(plant_outdoor_ppm=0.0),
                    dict(plant_generation_lh=0.0)):
            with self.subTest(**{key: repr(value) for key, value in bad.items()}), self.assertRaises(ValueError):
                svb.Scenario(**bad)
        with self.assertRaises(ValueError):
            svb.Scenario(days=True)

    def test_numpy_whole_numbers_are_days(self):
        scenario = svb.Scenario(days=np.int64(100))
        self.assertIs(type(scenario.days), int)
        self.assertTrue(scenario.is_protocol)


class TestLoopEquivalence(unittest.TestCase):
    """A library run equals a classical-runner run of the same arm, byte for byte."""

    def runner_run(self, arm_key: str, folder: str, n_days: int = 2, sensor_sigma: float = 0.0) -> dict[str, bytes]:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            classical.run_experiment(arm_key, n_days=n_days, output_dir=folder, sensor_sigma=sensor_sigma,
                                     tracker_path=None)
        return saved_bytes(folder, arm_key)

    def library_run(self, arm_key: str, folder: str, scenario: svb.Scenario) -> dict[str, bytes]:
        svb.run(arm(arm_key), scenario, name=arm_key).save(folder)
        return saved_bytes(folder, arm_key)

    def test_two_days_of_each_arm(self):
        for arm_key, sigma in (("pid_derived", 0.0), ("linear_dcv", 0.0), (REFERENCE_ARM, 0.0),
                               ("fixed_rate", 0.0), ("pid_derived", 75.0)):
            with self.subTest(arm=arm_key, sensor_sigma=sigma), tempfile.TemporaryDirectory() as by_runner, \
                    tempfile.TemporaryDirectory() as by_library:
                expected = self.runner_run(arm_key, by_runner, sensor_sigma=sigma)
                got = self.library_run(arm_key, by_library, svb.Scenario(days=2, sensor_noise_ppm=sigma))
                self.assertEqual(got, expected)

    def test_a_plant_change_and_a_stress_profile(self):
        for setting, value, scenario in (
                ("PLANT_GENERATION_LH", 22.66, svb.Scenario(days=2, plant_generation_lh=22.66)),
                ("PLANT_OUTDOOR_PPM", 500.0, svb.Scenario(days=2, plant_outdoor_ppm=500.0)),
                ("STRESS_PROFILE", "step-high", svb.Scenario(days=1, stress_profile="step-high"))):
            with self.subTest(setting=setting), mock.patch.object(classical, setting, value), \
                    tempfile.TemporaryDirectory() as by_runner, tempfile.TemporaryDirectory() as by_library:
                expected = self.runner_run("pid_derived", by_runner, n_days=scenario.days)
                self.assertEqual(self.library_run("pid_derived", by_library, scenario), expected)


class Drawing:
    """PID-Derived that also draws from the global RNG in every method, like exploration noise would."""

    def __init__(self, room: svb.RoomInfo) -> None:
        random.random()
        self.inner = arm("pid_derived")(room)

    def reset(self) -> None:
        random.random()
        self.inner.reset()

    def act(self, obs: svb.Observation) -> float:
        random.random()
        return self.inner.act(obs)

    def end_of_day(self, day: svb.DayRecord) -> None:
        random.random()


class TestShielding(unittest.TestCase):

    def test_a_drawing_controller_gets_the_same_days(self):
        plain = svb.run(arm("pid_derived"), TWO_DAYS)
        drawing = svb.run(Drawing, TWO_DAYS)
        for trace in TRACES:
            with self.subTest(trace=trace):
                pd.testing.assert_frame_equal(getattr(drawing, trace), getattr(plain, trace))


class TestActuatorRange(unittest.TestCase):

    def test_a_rate_that_is_not_a_number_within_range_stops_the_run(self):
        for rate in (4.5, -0.1, math.nan, math.inf, "2.0", None):
            with self.subTest(rate=repr(rate)), \
                    self.assertRaisesRegex(ValueError, "room 6, day 0, minute 480: Constant.act returned"):
                svb.run(lambda room: Constant(room, rate), ONE_ROOM_ONE_DAY)

    def test_rates_between_levels_are_kept_and_counted(self):
        between = svb.run(lambda room: Constant(room, np.float64(1.3)), ONE_ROOM_ONE_DAY)
        on_level = svb.run(lambda room: Constant(room, 1.25), ONE_ROOM_ONE_DAY)
        self.assertEqual((between.off_level_share, on_level.off_level_share), (1.0, 0.0))
        self.assertEqual(between.actions.loc[(6, 0), 1020], 1.3)
        self.assertEqual(svb.snap(1.3), 1.25)


class TestInformationLevels(unittest.TestCase):

    def first_observations(self, information: str) -> tuple[svb.Result, list[svb.Observation]]:
        result, recorders = recorded_run(svb.Scenario(days=1, rooms=(9,), sensor_noise_ppm=75.0), information)
        return result, recorders[9].observations

    def test_each_level_sees_what_it_declares(self):
        for information, sees_truth, sees_occupants in (("sensor", False, False),
                                                       ("sensor+occupancy", False, True),
                                                       ("true_state", True, True)):
            with self.subTest(information=information):
                result, observations = self.first_observations(information)
                self.assertEqual(len(observations), len(WORKING_MINUTES))
                true_co2 = [result.co2.loc[(9, 0), obs.minute] for obs in observations]
                read_co2 = [round(obs.co2_ppm, 2) for obs in observations]
                self.assertEqual(read_co2 == true_co2, sees_truth)
                occupants = [obs.occupants for obs in observations]
                expected = [result.people.loc[(9, 0), obs.minute] for obs in observations] if sees_occupants \
                    else [None] * len(observations)
                self.assertEqual(occupants, expected)
                self.assertEqual(result.information, information)

    def test_observation_fields(self):
        _, observations = self.first_observations("sensor")
        first = observations[0]
        self.assertEqual([obs.minute for obs in observations], WORKING_MINUTES)
        self.assertEqual((first.day, first.interval_min, first.target_ppm, first.limit_ppm), (0, 10, 1000.0, 1215.0))
        self.assertEqual((first.room.room, first.room.name, first.room.design_occupancy), (9, "Large meeting room", 24))

    def test_rooms_must_share_one_level(self):
        mixed = lambda room: Recorder(room, "true_state" if room.room == 6 else "sensor")  # noqa: E731
        with self.assertRaisesRegex(ValueError, "different information levels"):
            svb.run(mixed, svb.Scenario(days=1, rooms=(6, 9)))

    def test_an_unknown_level_is_refused(self):
        with self.assertRaisesRegex(ValueError, "not one of"):
            svb.run(lambda room: Recorder(room, "oracle"), ONE_ROOM_ONE_DAY)


class TestEndOfDay(unittest.TestCase):

    def test_each_room_gets_its_day(self):
        result, recorders = recorded_run(svb.Scenario(days=2, rooms=(6, 9)))
        for room in (6, 9):
            days = recorders[room].days
            self.assertEqual([record.day for record in days], [0, 1])
            for record in days:
                with self.subTest(room=room, day=record.day):
                    row = (room, record.day)
                    self.assertEqual(list(record.minutes), WORKING_MINUTES)
                    np.testing.assert_array_equal(record.readings_ppm, result.co2.loc[row, WORKING_MINUTES])
                    np.testing.assert_array_equal(record.actions_ach, result.actions.loc[row, WORKING_MINUTES])
                    self.assertEqual(record.kpis, compute_daily_kpis(record.readings_ppm, record.actions_ach, 10,
                                                                     ROOM_VOLUMES[room]))

    @needs("llm")
    def test_the_nightly_view_is_llm_tuners(self):
        import simventurebench.runners.llm_tuner as tuner

        result, recorders = recorded_run(svb.Scenario(days=2, sensor_noise_ppm=75.0))
        logger = ExperimentLogger(rooms=ROOMS, n_days=2, timestep=10)
        logger.co2, logger.actions, logger.people = result.co2, result.actions, result.people
        nightly_sensor = NoisySensor(sigma_ppm=75.0, seed=NIGHTLY_NOISE_SEED)
        for day in (0, 1):
            shown_to_tuner = tuner._compute_room_kpis(logger, day, nightly_sensor)
            for room in ROOMS:
                with self.subTest(day=day, room=room):
                    self.assertEqual(recorders[room].days[day].kpis, shown_to_tuner[room])


class TestResult(unittest.TestCase):

    def test_kpis_per_room(self):
        kpis = svb.run(arm("pid_derived"), TWO_DAYS).kpis()
        self.assertEqual(list(kpis.index), ROOMS)
        self.assertIn("pct_time_above_limit", kpis.columns)

    def test_save_refuses_a_folder_that_holds_a_run(self):
        result = svb.run(arm("pid_derived"), svb.Scenario(days=1, rooms=(6,)), name="pid_derived")
        with tempfile.TemporaryDirectory() as folder:
            result.save(folder)
            with self.assertRaises(FileExistsError):
                result.save(folder)
            result.save(folder, overwrite=True)

    def test_save_and_load_round_trip(self):
        result = svb.run(arm("pid_derived"), TWO_DAYS, name="pid_derived")
        with tempfile.TemporaryDirectory() as folder:
            back = svb.load(result.save(folder))
        for attribute in ("name", "scenario", "controller", "information", "off_level_share", "elapsed_s"):
            self.assertEqual(getattr(back, attribute), getattr(result, attribute))
        for trace in TRACES:
            pd.testing.assert_frame_equal(getattr(back, trace), getattr(result, trace))

    def test_the_name_defaults_to_the_class_and_must_be_a_file_prefix(self):
        self.assertEqual(svb.run(Constant, ONE_ROOM_ONE_DAY).name, "Constant")
        with self.assertRaisesRegex(ValueError, "file prefix"):
            svb.run(Constant, ONE_ROOM_ONE_DAY, name="runs/mine")


if __name__ == "__main__":
    unittest.main()
