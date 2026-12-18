"""Tests for Meta's reply schema on Anthropic (2026-09-26).

agno sends a Claude model's output schema through ``anthropic.transform_schema``,
which rewrites ``time_overrides: dict[str, list[VentRule]]`` to an object with no
properties: Haiku could only ever return ``{}``, silently wiping Meta's period
overrides every night (Meta v7 has them in 400/400 strategies). These pin the
explicit schema that fixes it and that every other provider is left untouched.

Run from the repo root::

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path


from install_groups import require  # noqa: E402

require("llm")

from anthropic import transform_schema  # noqa: E402

from simventurebench.llm.providers import resolve_model_id  # noqa: E402
from simventurebench.llm.schemas import (REASONING_MAX_CHARS, StrategyReply, TimeOverrideTables,  # noqa: E402
                             VentilationStrategy, VentRule)
from simventurebench.llm.strategist import StrategyReviser  # noqa: E402
from simventurebench.llm.utils import _BUCKET_ORDER  # noqa: E402

RULES = [VentRule(co2_ceiling=900.0, ach=1.0), VentRule(co2_ceiling=2000.0, ach=4.0)]


class TestTheSchemaAnthropicReceives(unittest.TestCase):

    def test_the_old_schema_leaves_no_room_for_overrides(self):
        # The defect itself: if this ever stops holding, the explicit schema may be retired.
        overrides = transform_schema(VentilationStrategy.model_json_schema())["properties"]["time_overrides"]
        self.assertEqual(overrides.get("properties"), {})

    def test_the_reply_schema_keeps_every_period(self):
        schema = transform_schema(StrategyReply.model_json_schema())
        ref = schema["properties"]["time_overrides"]["$ref"].split("/")[-1]
        self.assertEqual(list(schema["$defs"][ref]["properties"]), _BUCKET_ORDER)

    def test_the_periods_are_the_controllers_labels(self):
        self.assertEqual(list(TimeOverrideTables.model_fields), _BUCKET_ORDER)


class TestToStrategy(unittest.TestCase):

    def test_tables_round_trip_and_empty_ones_are_dropped(self):
        reply = StrategyReply(room_id=6, rules=RULES, time_overrides=TimeOverrideTables(lunch_peak=RULES))
        self.assertEqual(reply.to_strategy().time_overrides, {"lunch_peak": RULES})

    def test_the_model_writes_the_same_json_as_before(self):
        text = '{"room_id": 6, "rules": [], "time_overrides": {"morning": [{"co2_ceiling": 800, "ach": 2}]}}'
        self.assertEqual(list(StrategyReply.model_validate_json(text).to_strategy().time_overrides), ["morning"])

    def test_long_reasoning_is_cut_not_rejected(self):
        reply = StrategyReply(room_id=6, rules=RULES, reasoning="x" * 350)
        self.assertEqual(len(reply.to_strategy().reasoning), REASONING_MAX_CHARS)


class TestProviderRouting(unittest.TestCase):

    def test_only_anthropic_gets_the_reply_schema(self):
        # Built without a network call; the local arm of record keeps VentilationStrategy.
        local = StrategyReviser(provider="lmstudio", model_id="ministral-3-8b-instruct-2512@q4_k_m")
        self.assertIs(local._output_schema, VentilationStrategy)
        self.assertIs(local._build_agent("x").output_schema, VentilationStrategy)

    def test_haiku_resolves_to_the_dated_snapshot(self):
        self.assertEqual(resolve_model_id("anthropic", "claude-haiku-4.5"), "claude-haiku-4-5-20251001")


if __name__ == "__main__":
    unittest.main()
