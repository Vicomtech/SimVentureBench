"""The byte-identity gate: the baselines, run through svb.run, reproduce their deposited runs.

Each case runs 100 days through the library, saves the run, and compares it with the
deposit: whole files by their digests in ``results/MANIFEST.sha256``, as
``simventurebench verify --runs`` does, and the PID gain grid's 14-room files by the rows
of the four study rooms. It also checks the package data against its sources in the
deposit, and ``svb.compare(…, "paper")`` against the main table. About 4 min on an Apple M5.

It needs the fetched deposit, its derived tables and every install group, so it runs only when asked::

    simventurebench fetch-data
    simventurebench reproduce
    SVB_GATE=1 python -m unittest tests.test_library_gate -v     # from the repo root
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import simventurebench as svb
from simventurebench import baselines as b
from simventurebench import cli, paths
from simventurebench.analysis.paired import holm
from simventurebench.comparison import METRICS
from simventurebench.protocol.config import ROOMS

MANIFEST = paths.RESULTS / "MANIFEST.sha256"
TRACES = ("co2", "actions", "people")

#: (baseline, scenario, deposited run folder, its file prefix)
WHOLE_RUNS = (
    (b.FixedRate, svb.Scenario(), "fixed_rate", "fixed_rate"),
    (b.POnly, svb.Scenario(), "p_only", "p_only"),
    (b.LinearDCV, svb.Scenario(), "linear_dcv", "linear_dcv"),
    (b.VentReset, svb.Scenario(), "vent_reset", "vent_reset"),
    (b.PIDDerived, svb.Scenario(), "pid_derived", "pid_derived"),
    (b.OccupancyAware, svb.Scenario(), "occupancy_aware", "occupancy_aware"),
    (b.PIDDerived, svb.Scenario(sensor_noise_ppm=75.0), "pid_derived_noise75", "pid_derived"),
    (b.PIDDerived, svb.Scenario(day_set="v2"), "pid_derived_dayset2", "pid_derived"),
    (lambda room: b.PIDDerived(room, limit_override=True), svb.Scenario(), "pid_derived_limit_override",
     "pid_derived"),
    (b.MPCForecast, svb.Scenario(), "mpc_forecast", "mpc_forecast"),
    (lambda room: b.MPCForecast(room, forecast="realised"), svb.Scenario(), "mpc_forecast_realised_occupancy",
     "mpc_forecast"),
    (b.RLPPO, svb.Scenario(), "rl_ppo_policy1", "rl_ppo"),
)
#: A point of the PID gain grid: (tau_i, |k_p|, kd_mode).
GRID_POINT = (128.0, 0.0128, "kd_zero")


def study_room_rows(csv: Path, rooms: list[int]) -> list[str]:
    """The header and the rows of ``rooms`` of a saved trace."""
    header, *rows = csv.read_text().splitlines()
    return [header] + [row for row in rows if int(row.split(",", 1)[0]) in rooms]


@unittest.skipUnless(os.environ.get("SVB_GATE") == "1" and MANIFEST.exists(),
                     "the gate needs SVB_GATE=1 and the fetched deposit")
class TestLibraryGate(unittest.TestCase):

    def test_baselines_reproduce_their_runs(self):
        expected = cli.read_manifest(MANIFEST, paths.RESULTS)
        for baseline, scenario, folder, prefix in WHOLE_RUNS:
            with self.subTest(run=folder), tempfile.TemporaryDirectory() as tmp:
                saved = svb.run(baseline, scenario, name=prefix).save(tmp)
                for trace in TRACES:
                    deposited = paths.RESULTS / folder / f"{prefix}_{trace}.csv"
                    self.assertEqual(cli.digest(saved / f"{prefix}_{trace}.csv"), expected[deposited],
                                     f"{folder}/{deposited.name}")

    def test_a_gain_grid_point(self):
        from simventurebench.runners.pid_grid import config_tag

        deposited = paths.RESULTS / "pid_gain_grid" / config_tag(*GRID_POINT)
        with tempfile.TemporaryDirectory() as tmp:
            saved = svb.run(lambda room: b.PIDPerRoom(room, gains=GRID_POINT), name="pid").save(tmp)
            for trace in TRACES:
                with self.subTest(trace=trace):
                    self.assertEqual(study_room_rows(saved / f"pid_{trace}.csv", ROOMS),
                                     study_room_rows(deposited / f"pid_{trace}.csv", ROOMS))

    def test_pid_per_room_on_day_set_2(self):
        from simventurebench.runners.pid_grid import config_tag

        with tempfile.TemporaryDirectory() as tmp:
            saved = svb.run(b.PIDPerRoom, svb.Scenario(day_set="v2"), name="pid").save(tmp)
            for room, gains in b._per_room_gains().items():
                deposited = paths.RESULTS / "pid_gain_grid_dayset2" / config_tag(*gains)
                for trace in TRACES:
                    with self.subTest(room=room, trace=trace):
                        self.assertEqual(study_room_rows(saved / f"pid_{trace}.csv", [room]),
                                         study_room_rows(deposited / f"pid_{trace}.csv", [room]))

    def test_package_data_equals_its_sources(self):
        from simventurebench.sim.occupancy import load_occupancy_profiles

        medians = load_occupancy_profiles()
        for room in ROOMS:
            np.testing.assert_array_equal(b._mpc_profiles()[room], medians[room])
        self.assertEqual(b.PID_PER_ROOM_GAINS.read_bytes(),
                         (paths.RESULTS / "pid_gain_grid" / "per_room_oracle_split.csv").read_bytes())
        for n in range(1, b.N_RL_POLICIES + 1):
            with self.subTest(policy=n):
                self.assertEqual((b.RL_POLICIES / f"policy{n}.zip").read_bytes(),
                                 (paths.RESULTS / "rl_policies" / f"policy{n}" / "model.zip").read_bytes())

    def test_paper_mode_reproduces_the_main_table(self):
        from simventurebench.analysis.figures import MAIN_TABLE, table1
        from simventurebench.arms import ARMS

        table = svb.compare(svb.run(b.PIDDerived, name="my_pid"), "paper")
        record = table1(pd.read_csv(MAIN_TABLE)).rename(index=lambda key: ARMS[key].label)
        metrics, rows = list(METRICS), record.index
        tested = [row for row in rows if row != "PID-Derived"]
        np.testing.assert_array_equal(table.loc["my_pid", metrics], table.loc["PID-Derived", metrics])
        self.assertEqual((table.loc["my_pid", "gap_vs_pid_derived"], table.loc["my_pid", "p"]), (0.0, 1.0))
        # The main table is read back from main_table_daily.csv; the round trip moves the last
        # binary digit of some cells (at most 2.6e-16 relative on 4 Dec).
        np.testing.assert_allclose(table.loc[rows, metrics], record.loc[rows, metrics], rtol=1e-12)
        np.testing.assert_allclose(table.loc[rows, "pct_time_above_limit_ci95"], record.loc[rows, "pct_ci95"],
                                   rtol=1e-12)
        np.testing.assert_array_equal(table.loc[tested, "gap_vs_pid_derived"], record.loc[tested, "gap_vs_baseline"])
        self.assertEqual(holm(list(table.loc[tested, "p"])), list(record.loc[tested, "p_holm"]))


if __name__ == "__main__":
    unittest.main()
