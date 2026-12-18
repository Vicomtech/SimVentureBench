"""Tests that the LLM-PID-tuner's daily step limit is enforced, not just requested.

The prompt asks for at most MAX_DAILY_CHANGE per parameter per day; the code
used to clamp only to the search box, and in a development run the model moved |Kp| by ~49 %
while claiming to stay within 15 %.

Run from the repo root::

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path


from install_groups import require  # noqa: E402

require("llm")

from simventurebench.llm.pid_tuner import (  # noqa: E402
    KP_MAGNITUDE_MAX,
    MAX_DAILY_CHANGE,
    TAU_I_MIN_MIN,
    validate_gains,
)

CURRENT = {"kp_magnitude": 0.010, "tau_i_min": 40.0}


class TestStepLimit(unittest.TestCase):

    def test_a_49_percent_jump_is_cut_to_the_limit(self):
        # A development run, room 6, day 42: a ~49 % increase of |Kp| went through unclamped.
        gains = validate_gains({"kp_magnitude": 0.0149, "tau_i_min": 40.0}, CURRENT)
        self.assertAlmostEqual(gains["kp_magnitude"], 0.010 * (1 + MAX_DAILY_CHANGE))

    def test_both_directions_and_both_parameters(self):
        gains = validate_gains({"kp_magnitude": 0.001, "tau_i_min": 400.0}, CURRENT)
        self.assertAlmostEqual(gains["kp_magnitude"], 0.010 * (1 - MAX_DAILY_CHANGE))
        self.assertAlmostEqual(gains["tau_i_min"], 40.0 * (1 + MAX_DAILY_CHANGE))

    def test_changes_within_the_limit_pass_unchanged(self):
        proposal = {"kp_magnitude": 0.011, "tau_i_min": 36.0}
        self.assertEqual(validate_gains(proposal, CURRENT), proposal)

    def test_the_search_box_still_applies_after_the_step_limit(self):
        at_edge = {"kp_magnitude": KP_MAGNITUDE_MAX, "tau_i_min": TAU_I_MIN_MIN}
        gains = validate_gains({"kp_magnitude": 1.0, "tau_i_min": 1.0}, at_edge)
        self.assertEqual(gains, at_edge)

    def test_without_current_gains_only_the_box_applies(self):
        self.assertEqual(validate_gains({"kp_magnitude": 1.0, "tau_i_min": 40.0})["kp_magnitude"], KP_MAGNITUDE_MAX)


if __name__ == "__main__":
    unittest.main()
