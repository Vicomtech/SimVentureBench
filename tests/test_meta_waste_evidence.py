"""Tests for the Meta reviser's wasted-ventilation evidence (prompt v7).

In a development run of LLM-Rules the reviser never relaxed a base schedule: rooms 1
and 14 ran 4.9x and 7.0x the air they need, 80-83 % of it delivered below 800 ppm. v7
shows it that share and gives rule 3 a concrete trigger; with the evidence off the
prompts must stay the pre-v7 ones (checked against that run's templates when added).

Run from the repo root::

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path


from install_groups import require  # noqa: E402

require("llm")

from simventurebench.llm.schemas import VentilationStrategy, VentRule  # noqa: E402
from simventurebench.llm.strategist import WASTE_MARGIN, WASTE_TRIGGER_PCT, StrategyReviser  # noqa: E402
from simventurebench.protocol.ventilation import CO2_OPERATING_TARGET  # noqa: E402

FACTS = {"room_id": 1, "day": 3, "history": [], "buckets": [],
         "kpis": {"max_co2_ppm": 760.0, "mean_co2_ppm": 640.0, "pct_time_above_target": 0.0,
                  "pct_time_above_limit": 0.0, "vent_ach_h": 3.5, "pct_vent_wasted": 83.0}}
STRATEGY = VentilationStrategy(room_id=1, rules=[VentRule(co2_ceiling=700, ach=0.25),
                                                 VentRule(co2_ceiling=2000, ach=4.0)])


def compose(waste_evidence: bool) -> tuple[str, str]:
    reviser = StrategyReviser(provider="lmstudio", model_id="unused", waste_evidence=waste_evidence)
    return reviser._compose(FACTS, STRATEGY)


class TestWasteEvidence(unittest.TestCase):

    def test_on_the_reviser_sees_the_share_and_the_rule_that_acts_on_it(self):
        system, user = compose(True)
        threshold = CO2_OPERATING_TARGET - WASTE_MARGIN
        self.assertIn(f"ventilation delivered while CO2 < {threshold:.0f} ppm = 83% of yesterday's total", user)
        self.assertIn(f"if more than {WASTE_TRIGGER_PCT:.0f}% of yesterday's ventilation", system)

    def test_off_reproduces_e2b(self):
        system, user = compose(False)
        self.assertNotIn("delivered while", user)
        self.assertNotIn("Concretely", system)
        self.assertIn("do not over-ventilate to chase a perfect record.\n4. Make SMALL changes.", system)


if __name__ == "__main__":
    unittest.main()
