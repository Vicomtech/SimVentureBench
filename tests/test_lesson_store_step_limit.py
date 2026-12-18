"""Tests for the lesson store's step limit (2026-09-25, under test).

Loop v6 still overwrote a lesson's content every night, so one night's rewrite could
weaken a rule backed by 60-90 nights of support. With ``step_limit`` a rewrite moves an
existing rule at most one step.

Run from the repo root::

    python -m unittest tests.test_lesson_store_step_limit -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


from install_groups import require  # noqa: E402

require("llm")

from simventurebench.llm.lesson_store import LessonStore, limit_rewrite  # noqa: E402
from simventurebench.llm.prompts import METHOD_LOOP_FIXES  # noqa: E402
from simventurebench.llm.schemas import Lesson  # noqa: E402

ROOM = 6
# Room 6, nights 70 -> 71 of the v6 run: the rewrite behind the day-68 break.
NIGHT_70 = "If CO2 > **950 ppm** between **14:00–14:30**, set ACH to **3.75**."
NIGHT_71 = "If CO2 > **900 ppm** between **13:40–13:50**, set ACH to **2.25**."


class LimitRewriteCase(unittest.TestCase):
    def test_night_71s_rewrite_moves_one_step(self):
        self.assertEqual(limit_rewrite(NIGHT_70, NIGHT_71),
                         "If CO2 > **900 ppm** between **13:50–14:20**, set ACH to **3.50**.")

    def test_a_small_rewrite_passes_unchanged(self):
        small = "If CO2 > **925 ppm** between **14:10–14:30**, set ACH to **4.00**."
        self.assertEqual(limit_rewrite(NIGHT_70, small), small)

    def test_rules_without_a_window_limit_trigger_and_setpoint(self):
        self.assertEqual(limit_rewrite("If CO2 > **700 ppm**, set ACH to **3.50**",
                                       "If CO2 > **550 ppm**, set ACH to **4.00** immediately."),
                         "If CO2 > **650 ppm**, set ACH to **3.75** immediately.")

    def test_a_trigger_below_outdoor_co2_is_not_a_threshold_and_moves_freely(self):
        self.assertEqual(limit_rewrite("If CO2 > **300 ppm**, set ACH to **4.00** immediately.",
                                       "If CO2 > **850 ppm**, set ACH to **3.00** immediately."),
                         "If CO2 > **850 ppm**, set ACH to **3.75** immediately.")

    def test_a_flipped_comparison_or_unreadable_rewrite_is_held(self):
        self.assertIsNone(limit_rewrite(NIGHT_70, "If CO2 < **600 ppm**, set ACH to **0.00**"))
        self.assertIsNone(limit_rewrite(NIGHT_70, "Ventilate harder before lunch."))

    def test_an_unreadable_stored_rule_is_replaced_as_before(self):
        self.assertEqual(limit_rewrite("Ventilate harder before lunch.", NIGHT_71), NIGHT_71)

    def test_a_window_never_collapses(self):
        narrowed = limit_rewrite("If CO2 > **900 ppm** between **14:00–14:10**, set ACH to **3.00**.",
                                 "If CO2 > **900 ppm** between **14:20–13:50**, set ACH to **3.00**.")
        self.assertEqual(narrowed, "If CO2 > **900 ppm** between **14:10–14:20**, set ACH to **3.00**.")


class StoreCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def store(self, fixes):
        return LessonStore(Path(self.tmp.name) / f"l{len(fixes)}.md", room_id=ROOM, fixes=frozenset(fixes))

    def test_v6_is_unchanged_and_overwrites(self):
        self.assertNotIn("step_limit", METHOD_LOOP_FIXES)
        store = self.store(METHOD_LOOP_FIXES)
        store.update([Lesson(room_id=ROOM, pattern="afternoon_peak", guidance=NIGHT_70)])
        store.update([Lesson(room_id=ROOM, pattern="afternoon_peak", guidance=NIGHT_71)])
        self.assertEqual(store.pool()[0].guidance, NIGHT_71)

    def test_repeated_pushes_accumulate(self):
        store = self.store(METHOD_LOOP_FIXES | {"step_limit"})
        store.update([Lesson(room_id=ROOM, pattern="afternoon_peak", guidance=NIGHT_70)])
        for _ in range(6):
            store.update([Lesson(room_id=ROOM, pattern="afternoon_peak", guidance=NIGHT_71)])
        stored = store.pool()[0]
        self.assertEqual(stored.guidance, NIGHT_71)
        self.assertEqual(stored.support, 7)

    def test_a_held_rewrite_neither_overwrites_nor_corroborates(self):
        store = self.store(METHOD_LOOP_FIXES | {"step_limit"})
        store.update([Lesson(room_id=ROOM, pattern="afternoon_peak", guidance=NIGHT_70)])
        flipped = Lesson(room_id=ROOM, pattern="afternoon_peak", guidance="If CO2 < **600 ppm**, set ACH to **0.00**")
        store.update([flipped])
        self.assertEqual((store.pool()[0].guidance, store.pool()[0].support), (NIGHT_70, 1))
        self.assertEqual(store.last_held, [flipped])


if __name__ == "__main__":
    unittest.main()
