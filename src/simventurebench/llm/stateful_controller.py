"""Phase 2: Stateful LLM controller with trend and time context."""
from __future__ import annotations

from collections import deque
from typing import Any

from agno.agent import Agent

from simventurebench.llm.base_controller import BaseLLMController
from simventurebench.llm.prompts import (
    PHASE2_USER_TEMPLATE_NO_TREND,
    PHASE2_USER_TEMPLATE_WITH_TREND,
    control_system_prompt,
)
from simventurebench.llm.providers import build_model
from simventurebench.llm.schemas import ControlOutput
from simventurebench.llm.utils import (
    _build_interaction_record,
    _time_label,
    describe_exception,
    describe_failed_run,
    run_failed,
)
from simventurebench.protocol.ventilation import CO2_OPERATING_TARGET, CO2_SCORING_LIMIT, discretise_ach


class StatefulController(BaseLLMController):
    """Phase 2: Stateful LLM controller with CO2 trend and time context.
    
    Extends Phase 1 by maintaining a history of recent CO2 readings to compute
    trend (ppm/min) and including time-of-day context in the prompt. This helps
    the model distinguish rising vs. falling CO2 and anticipate occupancy changes.
    
    Trend is computed over a configurable window of previous readings (e.g., last 5 steps).
    Trend is omitted from the prompt during the cold start (first N steps of each day).
    """

    def __init__(
        self,
        model_id: str = "ministral-3-8b-instruct-2512@q4_k_m",
        provider: str = "lmstudio",
        temperature: float = 0.0,
        think: bool = False,
        trend_window: int = 5,
        timestep: int = 5,
        co2_limit: float = CO2_SCORING_LIMIT,
        co2_target: float = CO2_OPERATING_TARGET,
        model: Any | None = None,
    ) -> None:
        """Initialize the stateful controller.
        
        Args:
            model_id: Provider model id (default: Ministral 3 8B, Q4_K_M, on LM Studio).
                Ignored when *model* is set.
            provider: Inference backend, one of ``simventurebench.llm.providers.PROVIDERS``
                (default "lmstudio"; "openrouter" for hosted).
                NOTE: backends are NOT interchangeable -- a local-vs-hosted check measured only
                42% decision agreement between local Q4_K_M and hosted, biased
                systematically toward more ventilation. Never mix them in an arm.
            temperature: LLM temperature (default 0.0 = deterministic).
            think: Thinking mode (default False; on LM Studio sent as reasoning_effort).
            trend_window: Number of previous steps to use for trend computation (default 5).
                         Trend is computed as (co2_now - co2_oldest) / (trend_window * timestep).
            timestep: Simulation timestep in minutes (default 5). Needed to convert trend to ppm/min.
            co2_limit: CO2 concentration limit [ppm] injected into the system prompt.
            model: Optional pre-built Agno model; when set, model_id and provider are not used.
        """
        super().__init__(co2_limit=co2_limit, co2_target=co2_target)
        self._trend_window = trend_window
        self._timestep = timestep
        self._history: deque[float] = deque(maxlen=trend_window)

        if model is None:
            model = build_model(provider, model_id, temperature=temperature, think=think)

        self._agent = Agent(
            model=model,
            instructions=control_system_prompt(co2_target=co2_target, co2_limit=co2_limit),
            output_schema=ControlOutput,
            use_json_mode=False,
            markdown=False,
            add_history_to_context=False,
            stream=False,
        )

    def reset(self) -> None:
        """Reset controller state between days.
        
        Clears both _current_ach and the CO2 history deque.
        """
        super().reset()
        self._history.clear()

    def __call__(self, co2: float, time_of_day: int, **kwargs) -> float:
        """Return mechanical ventilation ACH based on CO2, trend, and time.
        
        Args:
            co2: Current room CO2 concentration [ppm].
            time_of_day: Simulation minute (480–1020 during working hours).
            **kwargs: Unused (for interface compatibility).
        
        Returns:
            Mechanical ventilation rate [ACH], discretised and clamped.
        """
        trend = self._compute_trend(co2)
        time_label = _time_label(time_of_day)

        # Build prompt using the appropriate template
        if trend is not None:
            prompt = PHASE2_USER_TEMPLATE_WITH_TREND.format(
                co2=co2,
                trend=trend,
                time_label=time_label,
                current_ach=self._current_ach,
            )
        else:
            prompt = PHASE2_USER_TEMPLATE_NO_TREND.format(
                co2=co2,
                time_label=time_label,
                current_ach=self._current_ach,
            )

        # Only the model call may fail into the hold-current-ACH fallback; a bug in our
        # own code below must propagate, not be counted as an LLM failure. The reason
        # is recorded either way (agno usually returns errors rather than raising).
        try:
            response = self._agent.run(prompt)
        except Exception as exc:  # noqa: BLE001 -- provider boundary; reason recorded
            return self._hold(prompt, co2, trend, time_label, None, describe_exception(exc))

        if run_failed(response, ControlOutput):
            return self._hold(prompt, co2, trend, time_label, response, describe_failed_run(response))

        raw_ach = response.content.ach_rate
        self._current_ach = discretise_ach(raw_ach)
        self.last_interaction = _build_interaction_record(
            prompt=prompt,
            ach_raw=raw_ach,
            ach_final=self._current_ach,
            success=True,
            response=response,
            trend=trend,
            time_label=time_label,
        )
        self._history.append(co2)
        return self._current_ach

    def _hold(
        self,
        prompt: str,
        co2: float,
        trend: float | None,
        time_label: str,
        response: Any | None,
        error: str,
    ) -> float:
        """Record a failed call and hold the current ACH (the room keeps its last rate)."""
        self.last_interaction = _build_interaction_record(
            prompt=prompt,
            ach_final=self._current_ach,
            success=False,
            response=response,
            trend=trend,
            time_label=time_label,
            error=error,
        )
        self._history.append(co2)
        return self._current_ach

    def _compute_trend(self, co2_now: float) -> float | None:
        """Compute CO2 trend if history window is full.
        
        Trend is (co2_now - co2_oldest) / (trend_window * timestep) [ppm/min].
        Returns None if the window is not yet full (during cold start).
        
        Args:
            co2_now: Current CO2 reading.
        
        Returns:
            Trend in ppm/min, or None if history is not full.
        """
        if len(self._history) < self._trend_window:
            return None
        oldest_co2 = self._history[0]
        denominator = self._trend_window * self._timestep
        return (co2_now - oldest_co2) / denominator


