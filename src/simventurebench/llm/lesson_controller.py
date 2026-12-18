"""Phase 6: lesson-loop controller, with its lessons in markdown rather than SQLite.

Reads accumulated natural-language lessons from a markdown LessonStore at the
start of each day and injects them into the system prompt. Control logic (trend
computation, time context, Phase 2 user templates) is inherited unchanged from
StatefulController; only the system prompt differs.
"""
from __future__ import annotations

from typing import Any

from agno.agent import Agent

from simventurebench.llm.lesson_store import LessonStore
from simventurebench.llm.prompts import PHASE6_SYSTEM_PROMPT
from simventurebench.llm.providers import build_model
from simventurebench.llm.schemas import ControlOutput
from simventurebench.llm.stateful_controller import StatefulController
from simventurebench.protocol.ventilation import CO2_OPERATING_TARGET, CO2_SCORING_LIMIT


class LessonController(StatefulController):
    """Stateful controller that injects markdown-stored lessons into its prompt.

    On each ``reset()`` the controller reloads the current lessons and rebuilds
    its Agno Agent (cheap — no model reload). After ``freeze()`` the prompt is
    locked to a static snapshot for a clean evaluation phase.

    Args:
        lesson_store: Markdown-backed store of learned lessons for this room.
        model_id:     Provider model id for control. Ignored when *model* is set.
        temperature:  LLM temperature (0.0 = deterministic).
        think:        Thinking mode (on LM Studio sent as reasoning_effort).
        trend_window: Number of past steps for CO2 trend computation.
        timestep:     Simulation timestep [minutes].
        co2_limit:    CO2 limit [ppm] injected into the system prompt.
        model:        Optional pre-built Agno model; when set, model_id and provider
                      are not used.
    """

    def __init__(
        self,
        lesson_store: LessonStore,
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
        super().__init__(
            model_id=model_id,
            temperature=temperature,
            think=think,
            trend_window=trend_window,
            timestep=timestep,
            co2_limit=co2_limit,
            co2_target=co2_target,
            model=model,
        )
        self._store = lesson_store
        self._model_id = model_id
        self._provider = provider
        self._temperature = temperature
        self._think = think
        self._model = model
        self._frozen_prompt: str | None = None

    # ── Public interface ──────────────────────────────────────────────────────

    def reset(self) -> None:
        """Reset day state and rebuild the Agent with the latest lessons."""
        super().reset()
        if self._frozen_prompt is not None:
            self._build_agent(self._frozen_prompt)
        else:
            self._build_agent(self._compose_prompt())

    def freeze(self) -> str:
        """Lock the controller to the current lessons for the evaluation phase.

        Returns:
            The frozen system prompt string.
        """
        self._frozen_prompt = self._compose_prompt()
        self._build_agent(self._frozen_prompt)
        return self._frozen_prompt

    @property
    def frozen_prompt(self) -> str | None:
        """The frozen system prompt, set after freeze() is called."""
        return self._frozen_prompt

    # ── Private helpers ────────────────────────────────────────────────────────

    def _compose_prompt(self) -> str:
        """Phase 6 base prompt + the current rendered lessons block."""
        return (
            PHASE6_SYSTEM_PROMPT.format(co2_limit=self._co2_limit, co2_target=self._co2_target)
            + self._store.render_block()
        )

    def _build_agent(self, system_prompt: str) -> None:
        """Rebuild the Agno Agent with the given system prompt.

        Uses the injected model when provided (e.g. a remote OpenRouter model),
        otherwise builds one from the provider/id/temperature/think args.
        """
        model = self._model or build_model(
            self._provider, self._model_id, temperature=self._temperature, think=self._think
        )
        self._agent = Agent(
            model=model,
            instructions=system_prompt,
            output_schema=ControlOutput,
            use_json_mode=False,
            markdown=False,
            add_history_to_context=False,
            stream=False,
        )

    def __call__(self, co2: float, time_of_day: int, **kwargs: Any) -> float:
        """Return mechanical ventilation ACH (delegates to StatefulController)."""
        return super().__call__(co2, time_of_day, **kwargs)
