"""Tests for the lesson-store and reflector fixes of 2026-09-25.

A development run of LLM-Lessons regressed mid-run because its lesson store ratcheted advice past the
actuator (+20 ACH against 4.0), history accreted into the controller's prompt,
and a zero-score ranking froze the store. These pin the four fixes: the range check, the ranking with a
candidate pool, rule-only rendering, and the evidence the reflector now reads.

Run from the repo root::

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


from install_groups import require  # noqa: E402

require("llm")

import numpy as np  # noqa: E402

from simventurebench.llm.lesson_store import POOL_FACTOR, LessonStore, advises_out_of_range, rule_only  # noqa: E402
from simventurebench.llm.reflector import _format_current_lessons  # noqa: E402
from simventurebench.llm.schemas import Lesson  # noqa: E402

ROOM = 9
MAX_LESSONS = 5


def lesson(pattern: str, guidance: str = "Set 3.00 ACH above 900 ppm", kpi_delta: float = 0.0) -> Lesson:
    return Lesson(room_id=ROOM, pattern=pattern, guidance=guidance, kpi_delta=kpi_delta)


class StoreCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = LessonStore(Path(self.tmp.name) / "lessons.md", room_id=ROOM, max_lessons=MAX_LESSONS)


class TestOutOfRange(unittest.TestCase):
    """Texts taken from the stored lessons on disk."""

    def test_flags_advice_the_actuator_cannot_deliver(self):
        for text in ("Lower CO₂ trigger to **>620 ppm** for baseline **+12.00 ACH**",
                     "Increase baseline ACH to **5.00** at CO₂ >850 ppm",
                     "Raise ACH to **5.25** immediately when CO₂ >1000 ppm",
                     "Set ACH ≥**4.20 by [10:00]**"):
            with self.subTest(text=text):
                self.assertTrue(advises_out_of_range(text))

    def test_passes_co2_figures_times_steps_doses_and_in_range_advice(self):
        for text in ("Increase ACH threshold to **>980 ppm** for baseline +3.50",
                     "today's breach (+1479) persists despite +8.50 avg ACH",
                     "Set ACH at 10:30 to 3.75",
                     "Add **+0.50** baseline ACH when CO₂ trends near **1000 ppm**",
                     "**Raise ACH within ≤30 sec of breach**",
                     "vent=4.083 ACH·h; avoid over-correction",
                     "Raise ACH ≥4.00 within 2 min of CO₂ >1000 ppm"):
            with self.subTest(text=text):
                self.assertFalse(advises_out_of_range(text))


class TestUpdateRefusesOutOfRange(StoreCase):

    def test_a_new_out_of_range_lesson_does_not_enter(self):
        self.store.update([lesson("lunch", "Set baseline **+12.00 ACH** above 750 ppm")])
        self.assertEqual(self.store.pool(), [])
        self.assertEqual([l.pattern for l in self.store.last_rejected], ["lunch"])

    def test_it_neither_overwrites_nor_corroborates_the_lesson_it_matches(self):
        self.store.update([lesson("lunch", "Set 3.50 ACH above 900 ppm")])
        self.store.update([lesson("lunch", "Set baseline **+12.00 ACH** above 750 ppm")])
        (kept,) = self.store.pool()
        self.assertEqual((kept.guidance, kept.support), ("Set 3.50 ACH above 900 ppm", 1))


class TestRankingAndPool(StoreCase):

    def test_a_full_store_of_zero_effect_lessons_still_takes_new_patterns(self):
        # The freeze seen in development: every lesson at kpi_delta 0 used to keep the oldest five forever.
        self.store.update([lesson(f"old {i}") for i in range(MAX_LESSONS)])
        self.store.update([lesson("new")])
        self.assertIn("new", [l.pattern for l in self.store.pool()])

    def test_corroboration_outranks_effect_size(self):
        self.store.update([lesson("established")])
        self.store.update([lesson("established")])
        self.store.update([lesson("newcomer", kpi_delta=500.0)])
        self.assertEqual(self.store.current()[0].pattern, "established")

    def test_a_recurring_candidate_overtakes_a_rendered_lesson(self):
        self.store.update([lesson(f"old {i}") for i in range(MAX_LESSONS)])
        for _ in range(3):
            self.store.update([lesson("recurring")])
        self.assertIn("recurring", [l.pattern for l in self.store.current()])

    def test_the_pool_is_capped(self):
        self.store.update([lesson(f"p {i}") for i in range(POOL_FACTOR * MAX_LESSONS + 4)])
        self.assertEqual(len(self.store.pool()), POOL_FACTOR * MAX_LESSONS)
        self.assertEqual(len(self.store.current()), MAX_LESSONS)


class TestRuleOnlyRendering(StoreCase):

    def test_the_controller_never_sees_the_history_tail(self):
        guidance = "Set **4.00 ACH** above 750 ppm — today's breach (+1479) persists despite +8.50 avg ACH."
        self.assertEqual(rule_only(guidance), "Set **4.00 ACH** above 750 ppm")
        self.store.update([lesson("lunch", guidance)])
        block = self.store.render_block()
        self.assertIn("Set **4.00 ACH** above 750 ppm", block)
        self.assertNotIn("despite", block)


class TestParentheticalHistory(unittest.TestCase):

    def test_history_in_parentheses_is_dropped_and_time_windows_are_kept(self):
        # Both seen in the v5 reflector-only replay, 2026-09-25.
        self.assertEqual(
            rule_only("If CO2 > 850 ppm between 7:30–9:30 AM, apply **3.0 ACH** (previously 2.5; peak CO2 798 ppm yesterday)."),
            "If CO2 > 850 ppm between 7:30–9:30 AM, apply **3.0 ACH**.")
        self.assertEqual(
            rule_only("If CO2 > **850 ppm**, set ACH to **4.0** (reconfirm; yesterday max CO2=935 ppm, mean=512 ppm)"),
            "If CO2 > **850 ppm**, set ACH to **4.0**")
        self.assertEqual(rule_only("Set 4.00 ACH above 900 ppm (09:30–11:10)"), "Set 4.00 ACH above 900 ppm (09:30–11:10)")


class TestReflectorEvidence(unittest.TestCase):

    def setUp(self):
        self.minutes = np.arange(480, 1030, 10)
        self.ach = np.where((self.minutes >= 570) & (self.minutes <= 670), 3.0, 1.0)
        self.co2 = np.where(self.minutes == 600, 1300.0, 800.0)
        self.lessons = [lesson("morning spike (09:30–11:10)", "Set 4.00 ACH above 900 ppm — prior +3 failed"),
                        lesson("low ACH overall")]

    def test_each_lesson_gets_what_its_window_actually_got(self):
        text = _format_current_lessons(self.lessons, (self.co2, self.ach, self.minutes))
        self.assertIn("yesterday in 09:30–11:10: applied 3.00 ACH on average, peak CO2 1300 ppm", text)
        self.assertIn("yesterday in working hours:", text)

    def test_the_reflector_reads_rules_not_history(self):
        self.assertNotIn("prior +3 failed", _format_current_lessons(self.lessons))


if __name__ == "__main__":
    unittest.main()


class TestSwitches(unittest.TestCase):
    """Each v5 fix can be switched off; off must mean exactly v4's behaviour."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def store(self, fixes):
        return LessonStore(Path(self.tmp.name) / f"l{len(fixes)}{sorted(fixes)}.md", room_id=ROOM,
                           max_lessons=MAX_LESSONS, fixes=frozenset(fixes))

    def test_the_default_is_v6_all_on_is_v5_and_none_is_v4(self):
        # The Loop's prompt is pinned by content: PROMPT_VERSION is shared by every prompt
        # family and moved to v7 for a change to LLM-Rules' prompt only.
        from simventurebench.llm.prompts import (ALL_LOOP_FIXES, METHOD_LOOP_FIXES, PHASE6_REFLECT_SYSTEM_PROMPT,
                                     reflect_system_prompt)
        self.assertEqual(PHASE6_REFLECT_SYSTEM_PROMPT, reflect_system_prompt(METHOD_LOOP_FIXES))
        self.assertEqual(METHOD_LOOP_FIXES, ALL_LOOP_FIXES - {"range_prompt", "step_limit"})
        self.assertNotIn("THE ACTUATOR", PHASE6_REFLECT_SYSTEM_PROMPT)
        self.assertIn("THE ACTUATOR", reflect_system_prompt(ALL_LOOP_FIXES))
        v4 = reflect_system_prompt(frozenset())
        self.assertNotIn("THE ACTUATOR", v4)
        self.assertIn("5. Keep guidance under 140 characters", v4)
        self.assertIn("   concrete GUIDANCE (what to change), anchored to the observed KPI effect (kpi_delta).", v4)

    def test_the_range_prompt_alone_carries_the_actuator_text(self):
        from simventurebench.llm.prompts import ALL_LOOP_FIXES, reflect_system_prompt
        without_text = reflect_system_prompt(ALL_LOOP_FIXES - {"range_prompt"})
        self.assertNotIn("THE ACTUATOR", without_text)
        self.assertNotIn("between 0.0 and 4.0 ACH", without_text)
        self.assertEqual(without_text, reflect_system_prompt(ALL_LOOP_FIXES - {"range_prompt", "range_guard"}))

    def test_rules_stay_numbered_consecutively_whatever_is_switched_off(self):
        from simventurebench.llm.prompts import LOOP_FIXES, reflect_system_prompt
        for off in LOOP_FIXES:
            prompt = reflect_system_prompt(frozenset(LOOP_FIXES) - {off})
            numbers = [int(line.split(".")[0]) for line in prompt.splitlines() if line[:1].isdigit()]
            with self.subTest(off=off):
                self.assertEqual(numbers, list(range(1, len(numbers) + 1)))

    def test_without_ranking_the_zero_score_freeze_returns(self):
        store = self.store({"range_prompt", "range_guard", "evidence", "rules_only"})
        store.update([lesson(f"old {i}") for i in range(MAX_LESSONS)])
        store.update([lesson("new")])
        self.assertNotIn("new", [l.pattern for l in store.pool()])

    def test_without_the_range_guard_out_of_range_advice_enters(self):
        store = self.store({"range_prompt", "evidence", "rules_only", "ranking"})
        store.update([lesson("lunch", "Set baseline **+12.00 ACH** above 750 ppm")])
        self.assertEqual([l.pattern for l in store.pool()], ["lunch"])

    def test_without_rules_only_history_reaches_the_controller(self):
        store = self.store({"range_prompt", "range_guard", "evidence", "ranking"})
        store.update([lesson("lunch", "Set **4.00 ACH** above 750 ppm — despite +8.50 avg ACH.")])
        self.assertIn("despite", store.render_block())
