"""Phase 4: Deterministic evaluator and per-day KPI computation.

The evaluator analyses one day's CO2 and ACH data (working hours only)
and produces DailyAdvice entries for three failure patterns:

  1. Under-ventilation  — CO2 exceeded the operating target
  2. Over-ventilation   — CO2 stayed well below a floor while ACH was high
  3. Late response      — CO2 breached the limit before ACH was increased

No occupancy data is used. All analysis is based purely on observed CO2
levels, ACH settings, and time of day.

The BaseEvaluator ABC lets LLMEvaluator (below) be swapped in
without changing any other Phase 4 code.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from simventurebench.analysis.kpi import compute_daily_kpis
from simventurebench.llm.schemas import DailyAdvice
from simventurebench.llm.utils import CallStats, _time_label
from simventurebench.protocol.ventilation import CO2_OPERATING_TARGET, CO2_OVER_VENT_FLOOR, VENT_STEP, WH_START, discretise_ach


def _minute_to_hhmm(minute: int) -> str:
    """Convert a simulation minute to an HH:MM string."""
    return f"{minute // 60:02d}:{minute % 60:02d}"


def _format_window(start_minute: int, end_minute: int) -> str:
    """Format a time window as 'HH:MM–HH:MM'."""
    return f"{_minute_to_hhmm(start_minute)}–{_minute_to_hhmm(end_minute)}"


class BaseEvaluator(ABC):
    """Abstract base for Phase 4 evaluators.

    Subclasses receive per-day working-hours arrays and return a list of
    DailyAdvice entries for storage in SQLite and injection into the
    controller's next-day prompt.
    """

    @abstractmethod
    def evaluate(
        self,
        co2_wh: np.ndarray,
        ach_wh: np.ndarray,
        minutes_wh: np.ndarray,
        timestep: int,
        room: int,
        day: int,
    ) -> list[DailyAdvice]:
        """Analyse one day's data and return advice entries.

        Args:
            co2_wh:     CO2 readings during working hours [ppm], shape (N,).
            ach_wh:     Mechanical ACH settings during working hours, shape (N,).
            minutes_wh: Simulation minute for each step, shape (N,).
            timestep:   Minutes between consecutive readings.
            room:       Room ID.
            day:        Training day index (stored in DailyAdvice.day).

        Returns:
            List of DailyAdvice instances (may be empty).
        """
        ...


class DeterministicEvaluator(BaseEvaluator):
    """Rule-based evaluator detecting three ventilation failure patterns.

    All thresholds are configurable so they can be tuned per room or
    experiment without changing the detection logic.

    Patterns detected:
      1. Under-ventilation: CO2 > co2_target
      2. Over-ventilation:  CO2 < co2_over_vent_floor for >= sustained_steps
                            while ACH > ach_over_vent_min
      3. Late response:     CO2 crossed co2_target but ACH increase came
                            >= late_response_steps steps later

    Args:
        co2_target:         Detection threshold [ppm] -- the common operating
                            target every arm tracks, NOT the scoring limit.
                            This evaluator supplies control feedback to the
                            reflector; KPI scoring happens in simventurebench.analysis.kpi
                            against CO2_SCORING_LIMIT.
        co2_over_vent_floor: CO2 floor below which ventilation is wasteful [ppm].
                            Default :data:`simventurebench.protocol.ventilation.CO2_OVER_VENT_FLOOR`.
        ach_over_vent_min:  Minimum ACH that counts as over-ventilation.
                            Default 0.50.
        sustained_steps:    Minimum consecutive steps of over-ventilation
                            pattern required to generate advice.
                            Default 4 (= 20 min at TIMESTEP=5).
        late_response_steps: How many steps after the limit breach the ACH
                            increase must occur to be flagged as late.
                            Default 2 (= 10 min at TIMESTEP=5).
        max_ach_increment:  Maximum recommended ACH increase over the
                            observed ACH when under-ventilation is detected.
                            Default 1.0.
    """

    def __init__(
        self,
        co2_target: float = CO2_OPERATING_TARGET,
        co2_over_vent_floor: float = CO2_OVER_VENT_FLOOR,
        ach_over_vent_min: float = 0.50,
        sustained_steps: int = 4,
        late_response_steps: int = 2,
        max_ach_increment: float = 1.0,
    ) -> None:
        self.co2_target = co2_target
        self.co2_over_vent_floor = co2_over_vent_floor
        self.ach_over_vent_min = ach_over_vent_min
        self.sustained_steps = sustained_steps
        self.late_response_steps = late_response_steps
        self.max_ach_increment = max_ach_increment

    def evaluate(
        self,
        co2_wh: np.ndarray,
        ach_wh: np.ndarray,
        minutes_wh: np.ndarray,
        timestep: int,
        room: int,
        day: int,
    ) -> list[DailyAdvice]:
        """Detect ventilation issues and return structured advice."""
        advice: list[DailyAdvice] = []

        advice.extend(self._detect_under_ventilation(co2_wh, ach_wh, minutes_wh, room, day))
        advice.extend(self._detect_over_ventilation(co2_wh, ach_wh, minutes_wh, room, day))
        advice.extend(self._detect_late_response(co2_wh, ach_wh, minutes_wh, room, day, timestep))

        return advice

    # ── Private detection methods ──────────────────────────────────────────

    def _detect_under_ventilation(
        self,
        co2_wh: np.ndarray,
        ach_wh: np.ndarray,
        minutes_wh: np.ndarray,
        room: int,
        day: int,
    ) -> list[DailyAdvice]:
        """Find contiguous windows where CO2 exceeded the limit."""
        entries: list[DailyAdvice] = []
        n = len(co2_wh)
        i = 0
        while i < n:
            if co2_wh[i] <= self.co2_target:
                i += 1
                continue
            # Start of an exceedance window
            j = i
            while j < n and co2_wh[j] > self.co2_target:
                j += 1
            # Window is [i, j)
            window_co2 = co2_wh[i:j]
            window_ach = ach_wh[i:j]
            peak_co2 = float(window_co2.max())
            avg_ach = float(window_ach.mean())

            start_min = int(minutes_wh[i])
            end_min = int(minutes_wh[j - 1])
            time_label = _time_label(start_min)
            time_window = _format_window(start_min, end_min)

            # Scale recommended ACH proportionally to exceedance,
            # capped at avg_ach + max_ach_increment
            excess_fraction = (peak_co2 - self.co2_target) / self.co2_target
            increment = min(
                VENT_STEP + round(excess_fraction * 2.0 / VENT_STEP) * VENT_STEP,
                self.max_ach_increment,
            )
            recommended_ach = discretise_ach(avg_ach + increment)

            condition = f"CO2 > {self.co2_target:.0f} ppm during {time_label}"
            reasoning = (
                f"CO2 peaked at {peak_co2:.0f} ppm with avg ACH={avg_ach:.2f}; "
                f"increase to {recommended_ach:.2f}"
            )[:120]

            entries.append(DailyAdvice(
                room_id=room,
                day=day,
                time_window=time_window,
                condition=condition,
                recommended_ach=recommended_ach,
                reasoning=reasoning,
            ))
            i = j

        return entries

    def _detect_over_ventilation(
        self,
        co2_wh: np.ndarray,
        ach_wh: np.ndarray,
        minutes_wh: np.ndarray,
        room: int,
        day: int,
    ) -> list[DailyAdvice]:
        """Find sustained windows of unnecessary high ventilation."""
        entries: list[DailyAdvice] = []
        n = len(co2_wh)
        i = 0
        while i < n:
            is_over = (
                co2_wh[i] < self.co2_over_vent_floor
                and ach_wh[i] > self.ach_over_vent_min
            )
            if not is_over:
                i += 1
                continue
            j = i
            while (
                j < n
                and co2_wh[j] < self.co2_over_vent_floor
                and ach_wh[j] > self.ach_over_vent_min
            ):
                j += 1
            # Only emit advice if the pattern is sustained long enough
            if (j - i) >= self.sustained_steps:
                avg_co2 = float(co2_wh[i:j].mean())
                avg_ach = float(ach_wh[i:j].mean())
                start_min = int(minutes_wh[i])
                end_min = int(minutes_wh[j - 1])
                time_label = _time_label(start_min)
                time_window = _format_window(start_min, end_min)

                condition = f"CO2 < {self.co2_over_vent_floor:.0f} ppm and stable during {time_label}"
                reasoning = (
                    f"CO2 averaged {avg_co2:.0f} ppm with avg ACH={avg_ach:.2f}; "
                    f"reduce to 0.00"
                )[:120]

                entries.append(DailyAdvice(
                    room_id=room,
                    day=day,
                    time_window=time_window,
                    condition=condition,
                    recommended_ach=0.0,
                    reasoning=reasoning,
                ))
            i = j

        return entries

    def _detect_late_response(
        self,
        co2_wh: np.ndarray,
        ach_wh: np.ndarray,
        minutes_wh: np.ndarray,
        room: int,
        day: int,
        timestep: int,
    ) -> list[DailyAdvice]:
        """Find cases where ACH was raised only after CO2 already exceeded the limit."""
        entries: list[DailyAdvice] = []
        n = len(co2_wh)

        for i in range(1, n):
            # Detect breach crossing: CO2 just went above the limit
            if co2_wh[i - 1] <= self.co2_target and co2_wh[i] > self.co2_target:
                breach_minute = int(minutes_wh[i])
                breach_ach = float(ach_wh[i])

                # Look forward to find when ACH was meaningfully increased
                increased_at: int | None = None
                for k in range(i + 1, min(i + 1 + self.late_response_steps + 3, n)):
                    if ach_wh[k] > breach_ach + 0.24:
                        increased_at = k
                        break

                if increased_at is not None and (increased_at - i) >= self.late_response_steps:
                    # ACH was increased, but too late — recommend starting earlier
                    early_minute = max(breach_minute - self.late_response_steps * timestep, WH_START)
                    end_minute = breach_minute
                    time_label = _time_label(early_minute)
                    time_window = _format_window(early_minute, end_minute)

                    # Recommend the ACH that was eventually applied
                    recommended_ach = discretise_ach(float(ach_wh[increased_at]))

                    delay_min = (increased_at - i) * timestep
                    condition = f"CO2 approaching {self.co2_target:.0f} ppm during {time_label}"
                    reasoning = (
                        f"ACH raised {delay_min} min after breach at {_minute_to_hhmm(breach_minute)}; "
                        f"increase to {recommended_ach:.2f} earlier"
                    )[:120]

                    entries.append(DailyAdvice(
                        room_id=room,
                        day=day,
                        time_window=time_window,
                        condition=condition,
                        recommended_ach=recommended_ach,
                        reasoning=reasoning,
                    ))

        return entries


# ── Ablation evaluators (cells of the reflection ablation) ───────────────────

#: Sentinel for ``DailyAdvice.recommended_ach`` meaning "a problem occurred but no
#: direction is supplied". Rendered without a suggested ACH by the reflector.
NO_DIRECTION: float = -1.0


class BinaryEvaluator(BaseEvaluator):
    """Reports *that* the day went badly, never *which way* to move.

    The Stechly contrast cell. Stechly et al. Table 1 p.7 find all-error,
    first-error and binary feedback near-identical for LLM self-correction, and
    blind re-sampling with no feedback beating every critique condition in 3 of 4
    domains. Their tasks reset between attempts; a building day does not. This
    cell tests whether our result survives that objection: it keeps the
    evaluator's *reliability* (the verdict is computed, not sampled) while
    removing its *direction*, which §1.5 argues is the load-bearing part.

    Detection reuses :class:`DeterministicEvaluator` verbatim, so the two cells
    differ in exactly one thing -- whether the failure's direction is passed on.

    Args:
        **kwargs: Forwarded to :class:`DeterministicEvaluator`.
    """

    def __init__(self, **kwargs: Any) -> None:
        self._inner = DeterministicEvaluator(**kwargs)

    def evaluate(
        self,
        co2_wh: np.ndarray,
        ach_wh: np.ndarray,
        minutes_wh: np.ndarray,
        timestep: int,
        room: int,
        day: int,
    ) -> list[DailyAdvice]:
        """Return at most one directionless verdict for the day."""
        findings = self._inner.evaluate(co2_wh, ach_wh, minutes_wh, timestep, room, day)
        if not findings:
            return []
        return [
            DailyAdvice(
                room_id=room,
                day=day,
                time_window="full day",
                condition="today's ventilation performance was unsatisfactory",
                recommended_ach=NO_DIRECTION,
                reasoning="no direction supplied",
            )
        ]


class LLMEvaluator(BaseEvaluator):
    """An LLM detects and labels the failure windows, in place of the rule engine.

    The ``llm_evaluator`` ablation cell. Existing cells vary who *writes* the
    lesson but always compute the failure windows deterministically -- except
    ``pure_llm``, which has no evaluator at all. That confounds two hypotheses:

    * **H1** -- the failure signal must be *computed* (deterministic attribution).
    * **H2** -- the problem is *one agent judging itself* (no separation of roles).

    This cell holds the separation of roles but removes the determinism: a first
    model reads raw bucketed telemetry and emits the windows, a second turns them
    into lessons. Sound lessons implicate H2; a ``pure_llm``-style directional
    inversion implicates H1.

    Args:
        model_id: Provider model id (ignored when *model* is given).
        temperature: Sampling temperature.
        think: Enable thinking mode for qwen3-family models.
        co2_target: Operating target the evaluator judges against [ppm].
        model: Optional pre-built Agno model (e.g. a hosted model).
    """

    def __init__(
        self,
        model_id: str = "ministral-3-8b-instruct-2512@q4_k_m",
        provider: str = "lmstudio",
        temperature: float = 0.0,
        think: bool = False,
        co2_target: float = CO2_OPERATING_TARGET,
        model: Any | None = None,
    ) -> None:
        self._model_id = model_id
        self._temperature = temperature
        self._think = think
        self.co2_target = co2_target
        self._model = model
        self._provider = provider
        #: Nightly call counters -- see LLMReflector.stats. The ablation reports
        #: this rate separately: a dead evaluator renders to the reflector
        #: as "(none -- day was within limits)".
        self.stats = CallStats("llm_evaluator")

    def _build_agent(self, instructions: str) -> Any:
        from agno.agent import Agent

        from simventurebench.llm.providers import build_model
        from simventurebench.llm.schemas import DailyAdviceList

        # self._provider, never a pinned one: a call to the wrong endpoint fails
        # and is swallowed into "no advice", which renders to the reflector
        # identically to "the day was fine".
        model = self._model or build_model(
            self._provider, self._model_id,
            temperature=self._temperature, think=self._think,
        )
        return Agent(
            model=model,
            instructions=instructions,
            output_schema=DailyAdviceList,
            use_json_mode=False,
            markdown=False,
            add_history_to_context=False,
            stream=False,
        )

    def evaluate(
        self,
        co2_wh: np.ndarray,
        ach_wh: np.ndarray,
        minutes_wh: np.ndarray,
        timestep: int,
        room: int,
        day: int,
    ) -> list[DailyAdvice]:
        """Ask the evaluator model which periods went wrong.

        Returns an empty list on any failure, matching the reflector's convention
        that a bad model call degrades to "no advice" rather than crashing a run.
        """
        from simventurebench.analysis.kpi import ROOM_VOLUMES, compute_daily_kpis
        from simventurebench.llm.prompts import (
            PHASE6_EVAL_LLM_SYSTEM_PROMPT,
            PHASE6_EVAL_LLM_USER_TEMPLATE,
        )
        from simventurebench.llm.reflector import _format_buckets
        from simventurebench.llm.schemas import DailyAdviceList
        from simventurebench.llm.utils import bucketize_day

        kpis = compute_daily_kpis(co2_wh, ach_wh, timestep, ROOM_VOLUMES[room])
        instructions = PHASE6_EVAL_LLM_SYSTEM_PROMPT.format(
            co2_target=self.co2_target, room_id=room, day=day
        )
        prompt = PHASE6_EVAL_LLM_USER_TEMPLATE.format(
            day=day,
            max_co2_ppm=kpis.get("max_co2_ppm", 0.0),
            mean_co2_ppm=kpis.get("mean_co2_ppm", 0.0),
            pct_time_above_limit=kpis.get("pct_time_above_limit", 0.0),
            vent_ach_h=kpis.get("vent_ach_h", 0.0),
            buckets=_format_buckets(bucketize_day(co2_wh, ach_wh, minutes_wh)),
        )
        try:
            response = self._build_agent(instructions).run(prompt)
            if not isinstance(response.content, DailyAdviceList):
                error = f"unexpected response type {type(response.content).__name__}"
            elif "advice" not in response.content.model_fields_set:
                # `advice` defaults to []: a reply without the key is not "the day was fine".
                error = "reply has no 'advice' key"
            else:
                for a in response.content.advice:
                    a.room_id, a.day = room, day
                self.stats.record()
                return response.content.advice
        except Exception as exc:  # noqa: BLE001 -- counted, not swallowed
            error = f"{type(exc).__name__}: {str(exc)[:150]}"
        self.stats.record(error)
        return []
