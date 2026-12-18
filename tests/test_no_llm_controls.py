"""Tests for the no-LLM controls: PID with LLM-Meta's override, random and
rule-coded tuner proposals, and LLM-Meta's default table without revisions.

Each control must differ from its arm in exactly one respect: the override only
where the reading is at or above the limit, the two proposers only in where the
proposal comes from (the step limit and the box still apply), the default table
only in that it is never revised.

Run from the repo root::

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path


from install_groups import require  # noqa: E402

require("llm")

import simventurebench.runners.classical as runner  # noqa: E402
import simventurebench.runners.llm_tuner as tuner_runner  # noqa: E402
from simventurebench.llm.pid_tuner import (  # noqa: E402
    KP_MAGNITUDE_MAX,
    KP_MAGNITUDE_MIN,
    MAX_DAILY_CHANGE,
    TAU_I_MIN_MAX,
    TAU_I_MIN_MIN,
    RULE_EASE_BELOW_PPM,
    RULE_VARIANTS,
    RandomProposer,
    RuleProposer,
)
from simventurebench.llm.strategy_controller import _default_strategy  # noqa: E402
from simventurebench.controllers.pid_controller import PIDController  # noqa: E402
from simventurebench.protocol.ventilation import CO2_OPERATING_TARGET, CO2_SCORING_LIMIT, VENT_MAX  # noqa: E402

GAINS = {"kp_magnitude": 0.010256, "tau_i_min": 40.0}


class LimitOverrideControl(unittest.TestCase):
    def test_maximum_rate_at_and_above_the_limit_only(self):
        plain = PIDController(setpoint=CO2_OPERATING_TARGET)
        wrapped = runner.LimitOverride(PIDController(setpoint=CO2_OPERATING_TARGET))
        for co2 in (900.0, 1100.0, CO2_SCORING_LIMIT - 0.1):
            self.assertEqual(wrapped(co2, dt=10), plain(co2, dt=10))
        self.assertEqual(wrapped(CO2_SCORING_LIMIT, dt=10), VENT_MAX)
        self.assertEqual(wrapped(1400.0, dt=10), VENT_MAX)

    def test_flag_names_the_run_and_is_off_by_default(self):
        self.assertFalse(runner.PID_LIMIT_OVERRIDE)
        self.assertNotIn("_limit_override", runner.run_suffix(CO2_OPERATING_TARGET, 0.0))
        runner.PID_LIMIT_OVERRIDE = True
        try:
            self.assertIn("_limit_override", runner.run_suffix(CO2_OPERATING_TARGET, 0.0))
            self.assertIsInstance(runner._pid_global_arm(CO2_OPERATING_TARGET), runner.LimitOverride)
        finally:
            runner.PID_LIMIT_OVERRIDE = False
        self.assertIsInstance(runner._pid_global_arm(CO2_OPERATING_TARGET), PIDController)


class RandomProposalControl(unittest.TestCase):
    def propose(self, proposer: RandomProposer, gains: dict[str, float]) -> dict[str, float]:
        return proposer.tune_room(room=6, day=0, day_kpis={}, current_gains=gains, history=[]).gains

    def test_steps_stay_within_the_step_limit_and_the_box(self):
        proposer, gains = RandomProposer(seed=1), dict(GAINS)
        for _ in range(500):
            new = self.propose(proposer, gains)
            for key in gains:
                self.assertLessEqual(abs(new[key] / gains[key] - 1), MAX_DAILY_CHANGE + 1e-12)
            self.assertTrue(KP_MAGNITUDE_MIN <= new["kp_magnitude"] <= KP_MAGNITUDE_MAX)
            self.assertTrue(TAU_I_MIN_MIN <= new["tau_i_min"] <= TAU_I_MIN_MAX)
            gains = new

    def test_a_seed_reproduces_its_proposals(self):
        first = [self.propose(RandomProposer(seed=3), GAINS) for _ in range(1)]
        again = [self.propose(RandomProposer(seed=3), GAINS) for _ in range(1)]
        other = [self.propose(RandomProposer(seed=4), GAINS) for _ in range(1)]
        self.assertEqual(first, again)
        self.assertNotEqual(first, other)

    def test_runner_accepts_the_flag(self):
        self.assertEqual(tuner_runner.parse_args(["--random-proposals", "2"]).random_proposals, 2)
        self.assertIsNone(tuner_runner.parse_args([]).random_proposals)


class RuleProposalControl(unittest.TestCase):
    BREACH = {"max_co2_ppm": CO2_SCORING_LIMIT + 5}
    CLEAN = {"max_co2_ppm": RULE_EASE_BELOW_PPM + 10}
    LOW = {"max_co2_ppm": RULE_EASE_BELOW_PPM - 10}

    def propose(self, variant: str, today: dict, history: list[dict], hint: str = "") -> dict[str, float]:
        return RuleProposer(variant).tune_room(room=6, day=5, day_kpis=today, current_gains=dict(GAINS),
                                               history=history, oscillation_hint=hint).gains

    def test_breach_raises_the_gain_and_the_third_in_a_row_shortens_tau_i(self):
        first = self.propose("ease-first", self.BREACH, [self.CLEAN, self.BREACH])
        self.assertAlmostEqual(first["kp_magnitude"], GAINS["kp_magnitude"] * (1 + MAX_DAILY_CHANGE))
        self.assertEqual(first["tau_i_min"], GAINS["tau_i_min"])
        third = self.propose("ease-first", self.BREACH, [self.BREACH, self.BREACH])
        self.assertAlmostEqual(third["tau_i_min"], GAINS["tau_i_min"] * (1 - MAX_DAILY_CHANGE))

    def test_easing_only_well_below_the_target_and_by_the_variant_step(self):
        self.assertEqual(self.propose("ease-first", self.CLEAN, []), GAINS)
        for variant, (step, _) in RULE_VARIANTS.items():
            eased = self.propose(variant, self.LOW, [])
            self.assertAlmostEqual(eased["kp_magnitude"], GAINS["kp_magnitude"] * (1 - step), msg=variant)
            self.assertEqual(eased["tau_i_min"], GAINS["tau_i_min"])

    def test_hold_first_stops_easing_after_three_clean_days_and_ease_first_does_not(self):
        clean_streak = [self.LOW, self.LOW]
        self.assertEqual(self.propose("hold-first", self.LOW, clean_streak), GAINS)
        self.assertLess(self.propose("ease-first", self.LOW, clean_streak)["kp_magnitude"], GAINS["kp_magnitude"])
        self.assertLess(self.propose("hold-first", self.LOW, [self.LOW, self.BREACH])["kp_magnitude"],
                        GAINS["kp_magnitude"])

    def test_oscillation_holds_even_after_a_breach(self):
        self.assertEqual(self.propose("ease-first", self.BREACH, [], hint="OSCILLATION DETECTED"), GAINS)

    def test_runner_accepts_the_flag(self):
        self.assertEqual(tuner_runner.parse_args(["--rule-proposals", "hold-first"]).rule_proposals, "hold-first")
        self.assertIsNone(tuner_runner.parse_args([]).rule_proposals)


class DefaultTableControl(unittest.TestCase):
    def test_the_table_is_returned_unchanged(self):
        import simventurebench.runners.llm_rules as meta_runner
        strategy = _default_strategy(6)
        self.assertIs(meta_runner.KeepStrategy().revise({"kpis": {"max_co2_ppm": 1300.0}}, strategy), strategy)


if __name__ == "__main__":
    unittest.main()
