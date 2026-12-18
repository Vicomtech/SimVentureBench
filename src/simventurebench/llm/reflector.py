"""Phase 6: nightly reflectors that distil a day's facts into Lessons.

A reflector is the "evaluator" side of the lesson loop. Crucially, the facts it
receives are deterministic ground truth (KPIs + the DeterministicEvaluator's
worst windows) — the simulator is the independent critic, so a small model can
safely interpret its own day without grading its own opinion.

Three implementations:
  * DeterministicReflector — no LLM; converts evaluator advice straight to lessons.
  * LLMReflector           — one pluggable LLM call over rule-engine windows + KPIs.
  * PureLLMReflector       — LLM over a rule-free time-of-day telemetry table + KPIs
                             (no rule engine; the model diagnoses problems itself).

See BaseReflector.reflect for the ``facts`` contract.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from agno.agent import Agent

from simventurebench.llm.prompts import (
    METHOD_LOOP_FIXES,
    reflect_system_prompt,
    PHASE6_REFLECT_PURE_SYSTEM_PROMPT,
    PHASE6_REFLECT_PURE_USER_TEMPLATE,
    PHASE6_REFLECT_USER_TEMPLATE,
)
from simventurebench.llm.lesson_store import rule_only
from simventurebench.llm.providers import build_model
from simventurebench.llm.schemas import DailyAdvice, Lesson, LessonList
from simventurebench.llm.utils import CallStats
from simventurebench.protocol.ventilation import CO2_OPERATING_TARGET, CO2_SCORING_LIMIT


def _format_windows(advice: list[DailyAdvice]) -> str:
    """Render evaluator advice as the 'worst windows' fact block."""
    if not advice:
        return "  (none — day was within limits)"
    lines = []
    for a in advice:
        # A negative recommended_ach is the NO_DIRECTION sentinel: the evaluator
        # reported that something was wrong but deliberately withheld which way
        # to move (the binary_evaluator ablation cell). Rendering "suggest ACH
        # -1.00" would hand the reflector a direction the cell exists to remove.
        if a.recommended_ach < 0:
            lines.append(f"  - [{a.time_window}] {a.condition} ({a.reasoning})")
        else:
            lines.append(
                f"  - [{a.time_window}] {a.condition} → suggest ACH "
                f"{a.recommended_ach:.2f} ({a.reasoning})"
            )
    return "\n".join(lines)


#: A time window in a lesson's pattern or guidance: "(09:30–11:10)", "[11:45-13:00]".
_WINDOW = re.compile(r"(\d{1,2}):(\d{2})\s*[–-]\s*(\d{1,2}):(\d{2})")


def _applied_in_window(lesson: Lesson, day_arrays: tuple) -> str:
    """What the lesson's window actually got yesterday: mean applied ACH and peak CO2.

    The reflector used to see only its own previous advice, so it read "prior +9.25
    insufficient" as a reason to write +9.50 -- advice that was never applied (the
    actuator stops at 4.0; the controller was choosing ~2.6). This closes that loop.
    """
    co2, ach, minutes = (np.asarray(a, float) for a in day_arrays)
    window = _WINDOW.search(lesson.pattern) or _WINDOW.search(lesson.guidance)
    label, selected = "working hours", np.ones_like(minutes, bool)
    if window:
        lo = int(window[1]) * 60 + int(window[2])
        hi = int(window[3]) * 60 + int(window[4])
        inside = (minutes >= lo) & (minutes <= hi)
        if inside.any():
            label, selected = f"{window[1]}:{window[2]}–{window[3]}:{window[4]}", inside
    return (f"yesterday in {label}: applied {ach[selected].mean():.2f} ACH on average, "
            f"peak CO2 {co2[selected].max():.0f} ppm")


def _format_current_lessons(current: list[Lesson], day_arrays: tuple | None = None,
                            rules_only: bool = True) -> str:
    """Render the existing lessons for the reflector prompt: the rule, and what it got."""
    if not current:
        return "  (none yet)"
    return "\n".join(
        f"  - {l.pattern}: {rule_only(l.guidance) if rules_only else l.guidance} (support={l.support}"
        + (f"; {_applied_in_window(l, day_arrays)}" if day_arrays is not None else "")
        + ")"
        for l in current
    )


def _format_buckets(buckets: list[dict]) -> str:
    """Render a time-of-day telemetry breakdown (pure-LLM reflector input)."""
    if not buckets:
        return "  (no working-hours data)"
    return "\n".join(
        f"  - {b['label']:<14} mean_CO2={b['mean_co2']:.0f} peak_CO2={b['peak_co2']:.0f} "
        f"mean_ACH={b['mean_ach']:.2f}"
        for b in buckets
    )


class BaseReflector(ABC):
    """Abstract nightly reflector.

    Subclasses turn one day's deterministic facts into lesson updates.
    """

    @abstractmethod
    def reflect(self, facts: dict[str, Any], current: list[Lesson]) -> list[Lesson]:
        """Return lesson updates for one day.

        Args:
            facts:   {"day": int, "room_id": int, "kpis": dict (compute_daily_kpis)}
                     plus EITHER "advice": list[DailyAdvice] (rule-engine windows, used
                     by Deterministic/LLM reflectors) OR "buckets": list[dict]
                     (time-of-day telemetry from utils.bucketize_day, used by PureLLM).
            current: Lessons already in the store (for refine-vs-add decisions).

        Returns:
            List of Lesson updates (may be empty). The store merges these by
            pattern and applies corroboration / capping.
        """
        ...


class DeterministicReflector(BaseReflector):
    """Baseline reflector: convert evaluator advice into lessons, no LLM."""

    def reflect(self, facts: dict[str, Any], current: list[Lesson]) -> list[Lesson]:
        room_id = facts["room_id"]
        kpis = facts.get("kpis", {})
        exceedance = float(kpis.get("exceedance_ppm_min", 0.0))
        vent = float(kpis.get("vent_ach_h", 0.0))

        lessons: list[Lesson] = []
        for a in facts.get("advice", []):
            # Under-ventilation / late response use exceedance as effect size;
            # over-ventilation advice (recommend 0) uses ventilation effort.
            is_under = "CO2 >" in a.condition or "approaching" in a.condition
            kpi_delta = exceedance if is_under else vent
            lessons.append(
                Lesson(
                    room_id=room_id,
                    pattern=a.condition,
                    guidance=a.reasoning,
                    support=1,
                    kpi_delta=kpi_delta,
                )
            )
        return lessons


class LLMReflector(BaseReflector):
    """LLM reflector: one pluggable model call returning a LessonList.

    Args:
        model_id:    Provider model id (ignored when *model* is given).
        temperature: Sampling temperature (default 0.0 = deterministic).
        think:       Enable thinking mode for qwen3-family models.
        max_lessons: Maximum lessons requested per day (prompt instruction).
        model:       Optional pre-built Agno model (e.g. a cloud model).
    """

    def __init__(
        self,
        model_id: str = "ministral-3-8b-instruct-2512@q4_k_m",
        provider: str = "lmstudio",
        temperature: float = 0.0,
        think: bool = False,
        max_lessons: int = 5,
        co2_limit: float = CO2_SCORING_LIMIT,
        co2_target: float = CO2_OPERATING_TARGET,
        model: Any | None = None,
        fixes: frozenset[str] = METHOD_LOOP_FIXES,
    ) -> None:
        self._max_lessons = max_lessons
        # The v5 Loop fixes in force; off means v4's behaviour (leave-one-out tests).
        self._fixes = fixes
        self._co2_limit = co2_limit
        self._co2_target = co2_target
        self._model_id = model_id
        self._provider = provider
        self._temperature = temperature
        self._think = think
        self._model = model
        #: Nightly call counters. reflect() swallows every failure into "no
        #: lessons", which is indistinguishable from a genuinely quiet day.
        self.stats = CallStats("llm_reflector")

    def _build_agent(self, instructions: str) -> Agent:
        """Build a fresh reflector agent (cheap — no model reload).

        Structured output takes the native schema path on every provider; LM Studio
        rejects json-mode outright with a BadRequestError.
        """
        model = self._model or build_model(
            self._provider, self._model_id, temperature=self._temperature, think=self._think
        )
        return Agent(
            model=model,
            instructions=instructions,
            output_schema=LessonList,
            use_json_mode=False,
            markdown=False,
            add_history_to_context=False,
            stream=False,
        )

    def _compose(self, facts: dict[str, Any], current: list[Lesson]) -> tuple[str, str]:
        """Build (instructions, user_prompt) from rule-engine windows + KPIs.

        Overridden by PureLLMReflector to use a rule-free bucketed breakdown.
        """
        room_id = facts["room_id"]
        kpis = facts.get("kpis", {})
        instructions = reflect_system_prompt(self._fixes).format(
            max_lessons=self._max_lessons, room_id=room_id
        )
        prompt = PHASE6_REFLECT_USER_TEMPLATE.format(
            day=facts.get("day", 0),
            max_co2_ppm=kpis.get("max_co2_ppm", 0.0),
            mean_co2_ppm=kpis.get("mean_co2_ppm", 0.0),
            pct_time_above_limit=kpis.get("pct_time_above_limit", 0.0),
            vent_ach_h=kpis.get("vent_ach_h", 0.0),
            windows=_format_windows(facts.get("advice", [])),
            current_lessons=_format_current_lessons(
                current, facts.get("day_arrays") if "evidence" in self._fixes else None,
                rules_only="rules_only" in self._fixes),
        )
        return instructions, prompt

    def reflect(self, facts: dict[str, Any], current: list[Lesson]) -> list[Lesson]:
        """Ask the model for lessons; degrade to none on failure.

        A returned empty list is ambiguous by design -- it means both "the model
        proposed nothing" and "the call failed". ``self.stats`` is what
        distinguishes them; check it before reporting a run.
        """
        room_id = facts["room_id"]
        instructions, prompt = self._compose(facts, current)
        try:
            agent = self._build_agent(instructions)
            response = agent.run(prompt)
            if not isinstance(response.content, LessonList):
                # Previously fell off the end of the try with no else, so a
                # wrong-typed response was silently identical to a quiet day.
                error = f"unexpected response type {type(response.content).__name__}"
            elif "lessons" not in response.content.model_fields_set:
                # `lessons` defaults to [], so a reply without the key -- qwen3.5
                # under LM Studio's MLX engine ignores the schema -- would parse as
                # a quiet day. Only an explicit list, empty or not, is an answer.
                error = "reply has no 'lessons' key"
            else:
                lessons = response.content.lessons
                for lesson in lessons:
                    lesson.room_id = room_id
                self.stats.record()
                return lessons[: self._max_lessons]
        except Exception as exc:  # noqa: BLE001 -- counted, not swallowed
            error = f"{type(exc).__name__}: {str(exc)[:150]}"
        self.stats.record(error)
        return []


class PureLLMReflector(LLMReflector):
    """Pure-LLM reflector: no rule engine — only KPIs + a bucketed telemetry table.

    Identical machinery to LLMReflector (same agent build / parse), but the prompt
    omits the DeterministicEvaluator windows and instead presents a raw time-of-day
    breakdown. The model must diagnose problem periods and prescribe lessons itself.
    Consumes ``facts["buckets"]`` (from utils.bucketize_day) instead of ``facts["advice"]``.
    """

    def _compose(self, facts: dict[str, Any], current: list[Lesson]) -> tuple[str, str]:
        room_id = facts["room_id"]
        kpis = facts.get("kpis", {})
        instructions = PHASE6_REFLECT_PURE_SYSTEM_PROMPT.format(
            max_lessons=self._max_lessons, room_id=room_id,
            co2_limit=self._co2_limit, co2_target=self._co2_target
        )
        prompt = PHASE6_REFLECT_PURE_USER_TEMPLATE.format(
            day=facts.get("day", 0),
            co2_limit=self._co2_limit,
            co2_target=self._co2_target,
            max_co2_ppm=kpis.get("max_co2_ppm", 0.0),
            mean_co2_ppm=kpis.get("mean_co2_ppm", 0.0),
            pct_time_above_limit=kpis.get("pct_time_above_limit", 0.0),
            vent_ach_h=kpis.get("vent_ach_h", 0.0),
            buckets=_format_buckets(facts.get("buckets", [])),
            current_lessons=_format_current_lessons(current),
        )
        return instructions, prompt
