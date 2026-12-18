"""Tests for the LLM runners' --provider and --model: any model id, the runs of record by default.

Nothing here calls a model: the controllers and the tuner are built, not run.

Run from the repo root::

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import contextlib
import io
import unittest

from install_groups import require

require("llm")

from simventurebench.llm.pid_tuner import PIDTuner, RuleProposer  # noqa: E402
from simventurebench.llm.providers import model_suffix, provider_tag, resolve_model_id  # noqa: E402
from simventurebench.protocol.config import MODEL, PROVIDER  # noqa: E402
from simventurebench.runners import llm_lessons, llm_rules, llm_step, llm_tuner  # noqa: E402

LITERAL_ID = "org/some-model@q4"
RECORD_TAG = provider_tag(PROVIDER, resolve_model_id(PROVIDER, MODEL))


class TestLLMStep(unittest.TestCase):

    def test_the_default_is_the_run_of_record(self):
        arm = llm_step.ARMS["stateful"]()
        self.assertEqual((arm.provider, arm.model_tag), (PROVIDER, RECORD_TAG))

    def test_any_model_id_reaches_the_controller(self):
        arm = llm_step.stateful_arm(PROVIDER, LITERAL_ID)
        self.assertEqual(arm.model_tag, f"{PROVIDER}/{LITERAL_ID}")
        self.assertEqual(arm.make_controller()._agent.model.id, LITERAL_ID)

    def test_a_registered_name_resolves_per_provider(self):
        arm = llm_step.stateful_arm("openrouter", MODEL)
        self.assertEqual(arm.model_tag, provider_tag("openrouter", resolve_model_id("openrouter", MODEL)))
        self.assertNotEqual(arm.model_tag, RECORD_TAG)


class TestLLMTuner(unittest.TestCase):

    def test_defaults_are_the_run_of_record(self):
        args = llm_tuner.parse_args([])
        self.assertEqual((args.provider, args.model), (PROVIDER, MODEL))
        tuner = llm_tuner.make_tuner(args.provider, args.model)
        self.assertEqual(provider_tag(tuner.provider, tuner.model_id), RECORD_TAG)

    def test_any_model_id_reaches_the_tuner(self):
        args = llm_tuner.parse_args(["--provider", "lmstudio", "--model", LITERAL_ID])
        tuner = llm_tuner.make_tuner(args.provider, args.model)
        self.assertIsInstance(tuner, PIDTuner)
        self.assertEqual((tuner.provider, tuner.model_id), ("lmstudio", LITERAL_ID))

    def test_the_no_llm_controls_take_no_model(self):
        self.assertIsInstance(llm_tuner.make_tuner(PROVIDER, MODEL, rule_proposals="hold-first"), RuleProposer)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            llm_tuner.parse_args(["--rule-proposals", "hold-first", "--model", LITERAL_ID])


class TestRunFolders(unittest.TestCase):

    def test_another_provider_or_model_gets_a_folder_of_its_own(self):
        self.assertEqual(model_suffix(PROVIDER, MODEL), "")
        self.assertEqual(model_suffix("openrouter", MODEL), "_openrouter")
        for runner, record in ((llm_tuner, "llm_tuner"), (llm_rules, "llm_rules")):
            with self.subTest(runner=record):
                self.assertEqual(runner.default_output_dir(PROVIDER, MODEL), runner.OUTPUT_DIR)
                self.assertTrue(runner.default_output_dir(PROVIDER, LITERAL_ID).endswith(
                    f"{record}_org-some-model@q4"))


class TestLLMLessons(unittest.TestCase):

    def test_a_literal_id_makes_a_safe_folder_name(self):
        self.assertEqual(llm_lessons.folder_safe("mistralai/ministral-8b-2512"), "mistralai-ministral-8b-2512")
        self.assertEqual(llm_lessons.folder_safe("qwen3.5-9b"), "qwen3.5-9b")


if __name__ == "__main__":
    unittest.main()
