"""Tests for the per-model reasoning switch in :mod:`simventurebench.llm.providers`.

``build_model`` used to send ``reasoning_effort="none"`` to every LM Studio model.
That is right for ministral and qwen3.5-9b and fatal for gemma-4-e2b, which
then reasons for ~7,900 tokens and returns empty content -- with no failed call
to show for it (2026-09-24). These tests pin the per-model lookup, and the
guarantee that the models behind existing results still send exactly "none".

Run from the repo root::

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock


from install_groups import needs  # noqa: E402
from simventurebench.llm import providers  # noqa: E402
from simventurebench.llm.providers import (  # noqa: E402
    DEFAULT_THINK_OFF_EFFORT,
    MODEL_REGISTRY,
    build_model,
    resolve_model_id,
    think_off_effort,
)

PROVIDER = "lmstudio"
#: Models behind reported results. Their request must not change.
REPORTED_MODELS = ("ministral-8b", "qwen3.5-9b")


class TestThinkOffEffort(unittest.TestCase):

    def test_reported_models_keep_none(self):
        for name in REPORTED_MODELS:
            with self.subTest(model=name):
                self.assertEqual(think_off_effort(PROVIDER, name), "none")

    def test_unregistered_id_gets_default(self):
        self.assertEqual(think_off_effort(PROVIDER, "vendor/unregistered-model"),
                         DEFAULT_THINK_OFF_EFFORT)

    def test_provider_ids_are_unique(self):
        # The id lookup returns the first match; two models sharing an id would
        # silently take the first one's setting.
        ids = [spec.ids[PROVIDER] for spec in MODEL_REGISTRY.values() if PROVIDER in spec.ids]
        duplicates = [i for i, n in Counter(ids).items() if n > 1]
        self.assertEqual(duplicates, [])


@needs("llm")
class TestRequireServer(unittest.TestCase):
    """A run without a local server stops before day 0, not after a day of failed calls."""

    def test_no_local_server_stops_the_run(self):
        closed = "http://127.0.0.1:9/v1"  # the discard port: nothing listens there
        with mock.patch.object(providers, "LMSTUDIO_BASE_URL", closed), self.assertRaises(SystemExit) as stop:
            providers.require_server("lmstudio")
        self.assertIn(f"no server at {closed}", str(stop.exception))

    def test_hosted_providers_are_not_checked(self):
        self.assertIsNone(providers.require_server("openrouter"))


@needs("llm")
class TestBuildModelSendsIt(unittest.TestCase):
    """What build_model hands the client -- the layer that was hard-coded before."""

    def _sent(self, model: str, think: bool = False):
        return getattr(build_model(PROVIDER, model, think=think), "reasoning_effort", None)

    def test_reported_models_send_none(self):
        for name in REPORTED_MODELS:
            with self.subTest(model=name):
                self.assertEqual(self._sent(resolve_model_id(PROVIDER, name)), "none")

    def test_think_on_sends_nothing(self):
        self.assertIsNone(self._sent(resolve_model_id(PROVIDER, "ministral-8b"), think=True))


if __name__ == "__main__":
    unittest.main()
