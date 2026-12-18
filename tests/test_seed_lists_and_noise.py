"""Tests for the second seed list and the sensor-noise flag of the two nightly LLM runners.

The second list scores arms on days no design decision has seen; it must never mix
with the first, in values, in result directories or in the pairing reference. The
noise flag must leave a noiseless run exactly as it was.

Run from the repo root::

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

from install_groups import needs  # noqa: E402
from simventurebench import paths
import os
import subprocess
import sys
import unittest
from pathlib import Path


import numpy as np  # noqa: E402

from simventurebench.protocol import seeds  # noqa: E402
from simventurebench.protocol.sensor_noise import NIGHTLY_NOISE_SEED, NOISE_SEED, NoisySensor  # noqa: E402

V2 = "v2-100d"


def under_list(seed_list: str, code: str) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter with the given seed list selected."""
    env = {**os.environ, "SVB_SEED_LIST": seed_list}
    return subprocess.run([sys.executable, "-c", code], cwd=paths.ROOT, env=env,
                          capture_output=True, text=True)


class SecondSeedList(unittest.TestCase):
    def test_lists_are_disjoint_and_sorted(self):
        lists = seeds.SEED_LISTS
        self.assertEqual(sorted(lists), ["v1-100d", "v2-100d", "v3-100d", "v4-100d", "v5-100d"])
        for name, values in lists.items():
            self.assertEqual(len(set(values)), 100, name)
            self.assertEqual(list(values), sorted(values), name)
        names = sorted(lists)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                self.assertFalse(set(lists[a]) & set(lists[b]), f"{a} and {b} overlap")

    @needs("rl")
    def test_lists_are_below_the_rl_training_seeds(self):
        from simventurebench.controllers.rl_env import TRAIN_SEED_MIN

        for name, values in seeds.SEED_LISTS.items():
            self.assertLess(max(values), TRAIN_SEED_MIN, name)

    def test_default_is_the_first_list_with_no_suffix(self):
        if "SVB_SEED_LIST" in os.environ:
            self.skipTest("a seed list is selected in this environment")
        self.assertEqual(seeds.SEED_LIST_ID, "v1-100d")
        self.assertEqual(seeds.SEEDS, seeds.SEED_LISTS["v1-100d"])
        self.assertEqual(seeds.SEED_LIST_SUFFIX, "")

    @needs("paper")  # the analysis side reads the list too
    def test_environment_selects_the_second_list_everywhere(self):
        result = under_list(V2, (
            "from simventurebench.protocol import seeds\n"
            "from simventurebench.analysis import pairing as c\n"
            "from simventurebench.runners import classical as r\n"
            "print(seeds.SEEDS[0], seeds.SEED_LIST_SUFFIX, c.REFERENCE.name, r.run_suffix(1000.0, 0.0))"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split(),
                         [str(seeds.SEED_LISTS[V2][0]), "_dayset2", "occupancy_aware_dayset2", "_dayset2"])

    def test_unknown_list_stops_the_import(self):
        result = under_list("v9-100d", "import simventurebench.protocol.seeds")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SVB_SEED_LIST", result.stderr)


class NightlyNoise(unittest.TestCase):
    def test_nightly_stream_is_separate_from_the_control_stream(self):
        self.assertNotEqual(NIGHTLY_NOISE_SEED, NOISE_SEED)

    @needs("llm")
    def test_noiseless_nightly_kpis_equal_the_true_ones(self):
        import simventurebench.runners.llm_tuner as tuner_runner

        logger = tuner_runner.ExperimentLogger(rooms=tuner_runner.ROOMS, n_days=1, timestep=tuner_runner.TIMESTEP)
        rng = np.random.default_rng(0)
        for minute in range(0, 1440, tuner_runner.TIMESTEP):
            co2 = {r: 600.0 + rng.uniform(0, 700) for r in tuner_runner.ROOMS}
            logger.record(0, minute, co2, {r: 1.0 for r in tuner_runner.ROOMS}, {r: 1 for r in tuner_runner.ROOMS})
        clean = tuner_runner._compute_room_kpis(logger, 0, NoisySensor(0.0))
        for r in tuner_runner.ROOMS:
            co2_wh, ach_wh, _ = logger.working_hours_arrays(r, 0)
            truth = tuner_runner.compute_daily_kpis(co2_wh, ach_wh, tuner_runner.TIMESTEP,
                                                    tuner_runner.ROOM_VOLUMES[r])
            self.assertEqual(clean[r], truth)
        noisy = tuner_runner._compute_room_kpis(logger, 0, NoisySensor(75.0, seed=NIGHTLY_NOISE_SEED))
        self.assertNotEqual(noisy, clean)

    @needs("llm")
    def test_both_nightly_runners_accept_the_flag(self):
        import simventurebench.runners.llm_tuner as tuner_runner

        self.assertEqual(tuner_runner.parse_args(["--sensor-sigma", "25"]).sensor_sigma, 25.0)
        result = subprocess.run([sys.executable, "-m", "simventurebench.runners.llm_rules", "--help"], cwd=paths.ROOT,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--sensor-sigma", result.stdout)


if __name__ == "__main__":
    unittest.main()
