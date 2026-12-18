"""Tests for svb.compare against baselines; the "paper" mode is in the gate (it needs the deposit).

Run from the repo root::

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import dataclasses
import math
import unittest

import numpy as np

from install_groups import needs

import simventurebench as svb
from simventurebench import comparison as c
from simventurebench.analysis.paired import holm
from simventurebench.baselines import FixedRate, PIDDerived

TWO_DAYS = svb.Scenario(days=2)
METRICS = list(c.METRICS)


class TestBaselineMode(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.mine = svb.run(PIDDerived, TWO_DAYS, name="my_pid")
        cls.table = svb.compare(cls.mine, ["Linear-DCV"])

    def test_rows_and_columns(self):
        self.assertEqual(list(self.table.index), ["my_pid", "Linear-DCV", "PID-Derived", "Occupancy-Aware"])
        self.assertEqual(list(self.table.columns[:2]), ["pct_time_above_limit", "pct_time_above_limit_ci95"])
        for column in ("gap_vs_pid_derived", "p", "p_holm", "information", "off_level_share"):
            self.assertIn(column, self.table.columns)
        self.assertEqual(self.table.loc["Occupancy-Aware", "information"], "true_state")
        self.assertEqual(self.table.loc["Occupancy-Aware", "pct_at_target"], 100.0)

    def test_a_rerun_of_the_baseline_matches_its_row(self):
        np.testing.assert_array_equal(self.table.loc["my_pid", METRICS], self.table.loc["PID-Derived", METRICS])
        self.assertEqual((self.table.loc["my_pid", "gap_vs_pid_derived"], self.table.loc["my_pid", "p"]), (0.0, 1.0))
        self.assertTrue(math.isnan(self.table.loc["PID-Derived", "p"]))

    def test_baseline_runs_are_kept_for_the_next_call(self):
        kept = c._baseline_run("Linear-DCV", 0, TWO_DAYS)
        svb.compare(self.mine, ["Linear-DCV"])
        self.assertIs(c._baseline_run("Linear-DCV", 0, TWO_DAYS), kept)

    def test_unpaired_results_are_refused(self):
        other_days = svb.run(PIDDerived, svb.Scenario(days=2, day_set="v2"))
        unpaired = dataclasses.replace(self.mine, people=other_days.people)
        with self.assertRaisesRegex(ValueError, "not paired"):
            svb.compare(unpaired)

    def test_bad_requests_are_refused(self):
        for against, message in ((["PID-Global"], "unknown baselines"), ("papers", "'paper'")):
            with self.subTest(against=against), self.assertRaisesRegex(ValueError, message):
                svb.compare(self.mine, against)
        with self.assertRaisesRegex(ValueError, "protocol's 100 days"):
            svb.compare(self.mine, "paper")

    def test_a_result_named_like_an_arm_is_refused(self):
        # An arm outside the comparison, a printed name, and one of RL-PPO's policy runs.
        for name in ("pid_derived", "linear_dcv", "Linear-DCV", "rl_ppo", "rl_ppo_1"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "like an arm"):
                svb.compare(dataclasses.replace(self.mine, name=name), ["RL-PPO"])

    def test_no_test_without_both_meeting_rooms(self):
        table = svb.compare(svb.run(PIDDerived, svb.Scenario(days=1, rooms=(1, 14)), name="mine"))
        self.assertTrue(table[["gap_vs_pid_derived", "p", "p_holm"]].isna().all().all())

    @needs("rl")
    def test_rl_ppo_is_the_mean_of_its_ten_policies(self):
        scenario = svb.Scenario(days=1, rooms=(6,))
        table = svb.compare(svb.run(PIDDerived, scenario, name="mine"), ["RL-PPO"])
        policies = [c._baseline_run("RL-PPO", n, scenario) for n in range(10)]
        air = np.mean([policy.kpis().loc[6, "air_vol_m3"] for policy in policies])
        self.assertAlmostEqual(table.loc["RL-PPO", "air_vol_m3"], air, places=9)


class TestHelpers(unittest.TestCase):

    def test_paper_mode_problems_are_named_before_any_run(self):
        self.assertIn("protocol's 100 days", c.paper_mode_problem(TWO_DAYS))
        self.assertIn("protocol's 100 days", c.paper_mode_problem(svb.Scenario(day_set="v2")))

    def test_the_paper_tables_stop_becomes_a_value_error(self):
        def stops() -> None:
            raise SystemExit("pid_derived: 200 room-days, expected 400")

        with self.assertRaisesRegex(ValueError, "200 room-days"):
            c._paper_step(stops)

    def test_off_level_share_of_saved_actions_equals_the_runs(self):
        for factory in (FixedRate, PIDDerived):
            with self.subTest(baseline=factory.__name__):
                result = svb.run(factory, TWO_DAYS)
                self.assertEqual(c._off_level_share(result.actions), result.off_level_share)

    def test_light_holm_equals_statsmodels(self):
        try:
            from statsmodels.stats.multitest import multipletests
        except ImportError:
            self.skipTest("statsmodels is in the paper install group")
        rng = np.random.default_rng(0)
        for _ in range(20):
            pvals = list(rng.uniform(0, 0.2, rng.integers(1, 15)))
            self.assertEqual(holm(pvals), list(multipletests(pvals, method="holm")[1]))


if __name__ == "__main__":
    unittest.main()
