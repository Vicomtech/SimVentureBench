"""Regression tests for the Meta arm's day-0 default ladder.

Written after an LLM-Rules development run (2026-09-17): the Meta arm spent 13.67 of its
14.39 ACH-hours on this table, so the table -- not the LLM -- was the result. The
cause was the 2026-08-24 re-derivation hanging the inherited ladder's fractions on
the operating target when they had been written against the scoring limit of the
day (800 ppm), which pushed every breakpoint ~200 ppm low.

Run from the repo root::

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path


from install_groups import require  # noqa: E402

require("llm")

from simventurebench.llm.strategy_controller import (  # noqa: E402
    _LADDER_ACH,
    _LEGACY_CEILINGS,
    _LEGACY_FRAME,
    _default_strategy,
    evaluate_strategy,
)
from simventurebench.protocol.ventilation import (  # noqa: E402
    CO2_OPERATING_TARGET,
    CO2_OUTDOOR_PPM,
    CO2_SCORING_LIMIT,
    VENT_MAX,
)

#: Breakpoints are rounded to whole ppm, so fractions agree to about 1/800.
FRACTION_TOL = 2e-3
#: Working hours; any minute-of-day inside them selects the base table.
MIDDAY_MINUTE = 12 * 60


class DefaultLadderFrameTest(unittest.TestCase):
    """The ladder keeps its shape; only the band it is hung on may move."""

    def setUp(self) -> None:
        self.rules = _default_strategy(room_id=1).rules

    def test_breakpoints_keep_their_position_in_the_outdoor_to_limit_band(self) -> None:
        legacy_span = _LEGACY_FRAME[1] - _LEGACY_FRAME[0]
        current_span = CO2_SCORING_LIMIT - CO2_OUTDOOR_PPM
        for legacy, ach in zip(_LEGACY_CEILINGS, _LADDER_ACH):
            with self.subTest(ach=ach):
                rule = next(r for r in self.rules if r.ach == ach)
                self.assertAlmostEqual(
                    (rule.co2_ceiling - CO2_OUTDOOR_PPM) / current_span,
                    (legacy - _LEGACY_FRAME[0]) / legacy_span,
                    delta=FRACTION_TOL,
                )

    def test_full_ventilation_starts_between_the_target_and_the_limit(self) -> None:
        """Ramping must not be exhausted at the target, nor deferred past the limit."""
        top_rung = max(r.co2_ceiling for r in self.rules if r.ach < VENT_MAX)
        self.assertGreater(top_rung, CO2_OPERATING_TARGET)
        self.assertLess(top_rung, CO2_SCORING_LIMIT)

    def test_sitting_at_the_target_does_not_call_for_the_actuator_cap(self) -> None:
        strategy = _default_strategy(room_id=1)
        self.assertLess(
            evaluate_strategy(strategy, CO2_OPERATING_TARGET, MIDDAY_MINUTE), VENT_MAX
        )


if __name__ == "__main__":
    unittest.main()
