"""Tests for the Pistochini stress profiles: schedule shape, authority matching, forcing.

Run from the repo root::

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path


import simventurebench.runners.classical as runner  # noqa: E402
from simventurebench.controllers.clairvoyant import ideal_total_ach  # noqa: E402
from simventurebench.sim.simulator import BuildingSimulator  # noqa: E402
from simventurebench.protocol.stress_profiles import SCHEDULES, authority, force_profile, peak_people  # noqa: E402
from simventurebench.protocol.ventilation import CO2_OPERATING_TARGET, NATURAL_VENT_ACH, VENT_MAX, WH_START  # noqa: E402

ROOMS = [1, 6]
LONG_STEP_H = 1.0


def level_at(schedule, minute):
    return ([level for at, level in sorted(schedule.changes.items()) if at <= minute] or [0.0])[-1]


class TestSchedules(unittest.TestCase):

    def test_gradual_rises_holds_and_mirrors(self):
        gradual = SCHEDULES["gradual"]
        self.assertAlmostEqual(level_at(gradual, 29), 0.0)
        self.assertAlmostEqual(level_at(gradual, 30), 1 / 13)
        self.assertAlmostEqual(level_at(gradual, 90), 1.0)
        self.assertAlmostEqual(level_at(gradual, 179), 1.0)
        self.assertAlmostEqual(level_at(gradual, 180), 12 / 13)
        self.assertAlmostEqual(level_at(gradual, 240), 0.0)

    def test_step_blocks(self):
        step = SCHEDULES["step"]
        occupied = sum(level_at(step, m) for m in range(step.length_min))
        self.assertEqual(occupied, 3 * 90)


class TestAuthorityMatching(unittest.TestCase):

    def test_authorities_match_pistochini_table_1(self):
        for density, share in {"low": 0.25, "medium": 0.5833, "high": 0.8333}.items():
            self.assertAlmostEqual(authority(density), share, places=4)

    def test_peak_need_is_authority_share_of_maximum_airflow(self):
        for density in ("low", "medium", "high"):
            volume = 43.2
            need = ideal_total_ach(CO2_OPERATING_TARGET, peak_people(density, volume), volume, LONG_STEP_H)
            self.assertAlmostEqual(need, authority(density) * (VENT_MAX + NATURAL_VENT_ACH), places=6)


class TestForcing(unittest.TestCase):

    def setUp(self):
        saved = runner.STRESS_PROFILE
        self.addCleanup(setattr, runner, "STRESS_PROFILE", saved)

    def test_profile_reaches_every_room_and_names_the_run(self):
        sim = BuildingSimulator(rooms=ROOMS, timestep=10)
        sim.reset()
        force_profile(sim, "step-high")
        while sim.time_of_day < WH_START + 30:
            self.assertEqual(sum(sim.people.values()), 0)
            sim.step({room: 0.0 for room in ROOMS})
        for room in ROOMS:
            self.assertAlmostEqual(sim.people[room], peak_people("high", sim.volume[room]))
        runner.STRESS_PROFILE = "step-high"
        self.assertEqual(runner.run_suffix(CO2_OPERATING_TARGET, 0.0), "_stress-step-high")


if __name__ == "__main__":
    unittest.main()
