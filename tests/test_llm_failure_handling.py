"""Regression tests for how LLM controllers handle a failed model call.

Each LLM controller once wrapped its whole decision step in
``except Exception``, so a bug in our own code was counted as an "LLM failure" and
the run continued, and the reason for a genuine failure was never recorded. agno
also does not raise on provider errors: ``Agent.run`` returns a RunOutput with
``status = ERROR`` and the exception text as its content.

The contract tested here, with fake agents and no network:

* a failed model call -- raised or returned as ERROR -- holds the current setting,
  is marked unsuccessful, and records why;
* an errored run is a failure even if its content would parse;
* an exception in our own post-call code propagates.

Run from the repo root::

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


from install_groups import require  # noqa: E402

require("llm")

import numpy as np  # noqa: E402
from agno.run.base import RunStatus  # noqa: E402

from simventurebench.llm.evaluator import LLMEvaluator  # noqa: E402
from simventurebench.llm.interaction_logger import LLMInteractionLogger  # noqa: E402
from simventurebench.llm.reflector import LLMReflector  # noqa: E402
from simventurebench.llm.schemas import ControlOutput, DailyAdviceList, LessonList  # noqa: E402
from simventurebench.llm.stateful_controller import StatefulController  # noqa: E402
from simventurebench.llm.strategist import StrategyReviser  # noqa: E402
from simventurebench.llm.strategy_controller import _default_strategy  # noqa: E402

PROVIDER_ERROR = "Engine protocol predict stream timed out after 2 attempts"
HELD_ACH = 1.5


def run_output(content, status=RunStatus.completed):
    """A stand-in for agno's RunOutput: content, status, no metrics."""
    return SimpleNamespace(content=content, status=status, metrics=None)


class FakeAgent:
    """Returns a fixed response, or raises a fixed exception."""

    def __init__(self, response=None, raises: BaseException | None = None) -> None:
        self._response, self._raises = response, raises

    def run(self, _prompt):
        if self._raises is not None:
            raise self._raises
        return self._response


def build_controllers():
    """Every per-step LLM controller, each holding HELD_ACH, as (name, controller, call)."""
    controllers = [
        ("stateful", StatefulController(), lambda c: c(700.0, time_of_day=600)),
    ]
    for _, controller, _ in controllers:
        controller._current_ach = HELD_ACH
    return controllers


class TestControllerFailureContract(unittest.TestCase):

    def _check_held(self, controller, action, fragment):
        self.assertEqual(action, HELD_ACH)
        self.assertFalse(controller.last_interaction["success"])
        self.assertIn(fragment, controller.last_interaction["error"])

    def test_success_records_no_error(self):
        for name, controller, call in build_controllers():
            controller._agent = FakeAgent(run_output(ControlOutput(ach_rate=2.0)))
            with self.subTest(controller=name):
                self.assertEqual(call(controller), 2.0)
                self.assertTrue(controller.last_interaction["success"])
                self.assertNotIn("error", controller.last_interaction)

    def test_returned_provider_error_holds_and_records_reason(self):
        for name, controller, call in build_controllers():
            controller._agent = FakeAgent(run_output(PROVIDER_ERROR, RunStatus.error))
            with self.subTest(controller=name):
                self._check_held(controller, call(controller), PROVIDER_ERROR)
                self.assertIn("ERROR", controller.last_interaction["error"])

    def test_raised_exception_holds_and_records_reason(self):
        for name, controller, call in build_controllers():
            controller._agent = FakeAgent(raises=TimeoutError("read timed out"))
            with self.subTest(controller=name):
                self._check_held(controller, call(controller), "raised TimeoutError: read timed out")

    def test_errored_run_is_a_failure_even_if_content_parses(self):
        for name, controller, call in build_controllers():
            controller._agent = FakeAgent(run_output(ControlOutput(ach_rate=4.0), RunStatus.error))
            with self.subTest(controller=name):
                self._check_held(controller, call(controller), "ERROR")

    def test_wrong_content_type_holds_and_records_it(self):
        for name, controller, call in build_controllers():
            controller._agent = FakeAgent(run_output("I would ventilate a bit more"))
            with self.subTest(controller=name):
                self._check_held(controller, call(controller), "str")

    def test_bug_after_the_call_propagates(self):
        for name, controller, call in build_controllers():
            controller._agent = FakeAgent(run_output(ControlOutput(ach_rate=2.0)))
            module = sys.modules[type(controller).__module__]
            with self.subTest(controller=name), \
                    mock.patch.object(module, "discretise_ach", side_effect=RuntimeError("our bug")):
                with self.assertRaises(RuntimeError):
                    call(controller)


class TestStrategyReviserFailureContract(unittest.TestCase):

    def setUp(self):
        self.reviser = StrategyReviser(provider="lmstudio", model_id="ministral-3-8b-instruct-2512@q4_k_m")
        self.current = _default_strategy(6)
        self.facts = {"room_id": 6, "day": 3}

    def _revise_with(self, agent):
        with mock.patch.object(self.reviser, "_build_agent", return_value=agent):
            return self.reviser.revise(self.facts, self.current)

    def test_returned_provider_error_keeps_strategy_and_counts_reason(self):
        result = self._revise_with(FakeAgent(run_output(PROVIDER_ERROR, RunStatus.error)))
        self.assertIs(result, self.current)
        self.assertEqual((self.reviser.total_calls, self.reviser.total_failures), (1, 1))
        (reason,) = self.reviser.failure_reasons
        self.assertIn(PROVIDER_ERROR, reason)

    def test_raised_exception_keeps_strategy_and_counts_reason(self):
        result = self._revise_with(FakeAgent(raises=ConnectionError("refused")))
        self.assertIs(result, self.current)
        self.assertIn("raised ConnectionError: refused", next(iter(self.reviser.failure_reasons)))

    def test_success_is_validated_and_not_counted_as_failure(self):
        proposal = _default_strategy(99)
        result = self._revise_with(FakeAgent(run_output(proposal)))
        self.assertEqual(result.room_id, 6)
        self.assertEqual(self.reviser.total_failures, 0)

    def test_bug_in_validation_propagates(self):
        with mock.patch("simventurebench.llm.strategist.validate_strategy", side_effect=RuntimeError("our bug")):
            with self.assertRaises(RuntimeError):
                self._revise_with(FakeAgent(run_output(_default_strategy(6))))


class TestNightlyReplyWithoutListKey(unittest.TestCase):
    """Found before the ablation (2026-09-22): a reply without the list key is a failure, not a quiet day.

    ``LessonList.lessons`` and ``DailyAdviceList.advice`` default to ``[]``, so
    qwen3.5's off-schema reply parsed as a valid empty list and counted as a
    success. Replies are built with ``model_validate_json``, as agno parses them.
    """

    def setUp(self):
        self.reflector = LLMReflector(provider="lmstudio")
        self.evaluator = LLMEvaluator(provider="lmstudio")
        self.facts = {"day": 0, "room_id": 6, "kpis": {}, "advice": []}
        self.day = (np.full(55, 900.0), np.ones(55), np.arange(480, 1030, 10))

    def _reflect(self, reply_json):
        reply = run_output(LessonList.model_validate_json(reply_json))
        with mock.patch.object(self.reflector, "_build_agent", return_value=FakeAgent(reply)):
            return self.reflector.reflect(self.facts, [])

    def _evaluate(self, reply_json):
        reply = run_output(DailyAdviceList.model_validate_json(reply_json))
        with mock.patch.object(self.evaluator, "_build_agent", return_value=FakeAgent(reply)):
            return self.evaluator.evaluate(*self.day, 10, 6, 0)

    def test_reflector_reply_without_lessons_key_is_a_failure(self):
        self.assertEqual(self._reflect('{".morning": "If CO2 > 1000 ppm, increase ACH to 2.75."}'), [])
        self.assertEqual((self.reflector.stats.calls, self.reflector.stats.failures), (1, 1))
        self.assertIn("no 'lessons' key", self.reflector.stats.first_error)

    def test_reflector_explicit_empty_list_is_a_success(self):
        self.assertEqual(self._reflect('{"lessons": []}'), [])
        self.assertEqual(self.reflector.stats.failures, 0)

    def test_reflector_lessons_are_returned(self):
        (lesson,) = self._reflect('{"lessons": [{"room_id": 0, "pattern": "morning peak", "guidance": "raise ACH"}]}')
        self.assertEqual((lesson.pattern, lesson.room_id), ("morning peak", 6))
        self.assertEqual(self.reflector.stats.failures, 0)

    def test_evaluator_reply_without_advice_key_is_a_failure(self):
        self.assertEqual(self._evaluate('{"": "text/plain"}'), [])
        self.assertEqual(self.evaluator.stats.failures, 1)
        self.assertIn("no 'advice' key", self.evaluator.stats.first_error)

    def test_evaluator_explicit_empty_list_is_a_success(self):
        self.assertEqual(self._evaluate('{"advice": []}'), [])
        self.assertEqual(self.evaluator.stats.failures, 0)


class TestInteractionLogger(unittest.TestCase):

    def test_error_is_stored_and_summarised(self):
        log = LLMInteractionLogger()
        base = dict(day=0, room=6, minute=600, prompt="p", ach_raw=None, ach_final=1.5, metrics=None)
        log.record(**base, success=False, error=f"ERROR: str: {PROVIDER_ERROR}")
        log.record(**base, success=True)
        self.assertEqual(log._records[0]["error"], f"ERROR: str: {PROVIDER_ERROR}")
        self.assertNotIn("error", log._records[1])
        out = io.StringIO()
        with redirect_stdout(out):
            log.print_summary()
        self.assertIn(PROVIDER_ERROR, out.getvalue())


if __name__ == "__main__":
    unittest.main()
