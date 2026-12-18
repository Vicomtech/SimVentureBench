"""Registry of reflector-ablation cells (the ablation of the nightly reflection).

The ablation holds controller, prompt, model, room and occupancy identical and
varies exactly one thing: **who identifies the failure, and who writes the lesson**.
Five cells span the ladder from a fully deterministic evaluator to no evaluator
at all::

    rules_write      rule engine detects  ->  rule engine writes the lesson
    full_findings    rule engine detects  ->  LLM writes the lesson
    llm_detects      LLM detects          ->  a second LLM writes the lesson
    verdict_only     rule engine detects, reports NO direction -> LLM writes
    nobody_detects   nobody detects; the LLM sees raw bucketed telemetry

``llm_detects`` separates H1 ("the signal must be computed") from H2 ("the
problem is one agent judging itself"); ``verdict_only`` is the Stechly Table 1
contrast, keeping the verdict's reliability while removing its direction.

Before this module the cell name was a bare string branched on in four places
across two runners (choice of reflector, of evaluator, of ``min_support``, and of
which facts key to fill). Adding two cells that way meant eight more branches, and
the two runners could drift apart silently -- so the mapping lives here once.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from simventurebench.llm.evaluator import BaseEvaluator, BinaryEvaluator, DeterministicEvaluator, LLMEvaluator
from simventurebench.llm.prompts import METHOD_LOOP_FIXES
from simventurebench.llm.reflector import BaseReflector, DeterministicReflector, LLMReflector, PureLLMReflector

#: Facts key each cell fills for its reflector. ``advice`` is the evaluator's
#: window list; ``buckets`` is the rule-free time-of-day telemetry breakdown.
FactsKey = str


@dataclass(frozen=True)
class CellSpec:
    """Everything that varies between two cells of the reflector ablation.

    Attributes:
        description: One-line summary, used in run banners and figure captions.
        build_evaluator: Builds the cell's evaluator, or None for no evaluator.
            Receives the reflector model kwargs so LLM-based evaluators can share
            the run's model configuration.
        build_reflector: Builds the cell's reflector from the run's model kwargs.
        min_support: Lessons must recur this many times before entering the
            prompt. Noisier cells need corroboration.
        facts_key: Which fact block the reflector consumes.
    """

    description: str
    build_evaluator: Callable[..., BaseEvaluator] | None
    build_reflector: Callable[..., BaseReflector]
    min_support: int
    facts_key: FactsKey


def _det_evaluator(*, over_vent_floor: float, **_: Any) -> BaseEvaluator:
    return DeterministicEvaluator(co2_over_vent_floor=over_vent_floor)


def _binary_evaluator(*, over_vent_floor: float, **_: Any) -> BaseEvaluator:
    return BinaryEvaluator(co2_over_vent_floor=over_vent_floor)


# `provider` is deliberately REQUIRED on every LLM builder below: a caller that
# forgot it would get a working object pointed at the wrong endpoint, every call
# would fail, and the failure would be
# swallowed into "no advice". Required means a forgotten kwarg is a TypeError at
# construction instead of a silently degraded run.
def _llm_evaluator(*, model_id: str, temperature: float, think: bool,
                   model: Any = None, provider: str, **_: Any) -> BaseEvaluator:
    return LLMEvaluator(model_id=model_id, temperature=temperature, think=think,
                        model=model, provider=provider)


def _det_reflector(**_: Any) -> BaseReflector:
    return DeterministicReflector()


def _llm_reflector(*, model_id: str, temperature: float, think: bool,
                   max_lessons: int, model: Any = None, provider: str,
                   loop_fixes: frozenset[str] = METHOD_LOOP_FIXES, **_: Any) -> BaseReflector:
    return LLMReflector(model_id=model_id, temperature=temperature, think=think,
                        max_lessons=max_lessons, model=model, provider=provider, fixes=loop_fixes)


def _pure_llm_reflector(*, model_id: str, temperature: float, think: bool,
                        max_lessons: int, model: Any = None, provider: str,
                        **_: Any) -> BaseReflector:
    return PureLLMReflector(model_id=model_id, temperature=temperature, think=think,
                            max_lessons=max_lessons, model=model, provider=provider)


CELLS: dict[str, CellSpec] = {
    "rules_write": CellSpec(
        description="rule engine detects and writes the lesson; no LLM in the loop",
        build_evaluator=_det_evaluator,
        build_reflector=_det_reflector,
        min_support=1,
        facts_key="advice",
    ),
    "full_findings": CellSpec(
        description="rule engine detects the windows; an LLM writes the lesson",
        build_evaluator=_det_evaluator,
        build_reflector=_llm_reflector,
        min_support=1,
        facts_key="advice",
    ),
    "llm_detects": CellSpec(
        description="an LLM detects the windows; a second LLM writes the lesson (H1 vs H2)",
        build_evaluator=_llm_evaluator,
        build_reflector=_llm_reflector,
        min_support=1,
        facts_key="advice",
    ),
    "verdict_only": CellSpec(
        description="rule engine reports only that the day was bad, with no direction (Stechly)",
        build_evaluator=_binary_evaluator,
        build_reflector=_llm_reflector,
        min_support=1,
        facts_key="advice",
    ),
    "nobody_detects": CellSpec(
        description="no evaluator; the LLM diagnoses raw bucketed telemetry itself",
        build_evaluator=None,
        build_reflector=_pure_llm_reflector,
        # Lessons written without any evaluator are the noisiest in the ladder, so
        # this is the one cell that asks for corroboration before a lesson is used.
        min_support=2,
        facts_key="buckets",
    ),
}

#: Ablation order, weakest configuration last.
CELL_ORDER: tuple[str, ...] = (
    "rules_write", "full_findings", "llm_detects", "verdict_only", "nobody_detects",
)


def get_cell(name: str) -> CellSpec:
    """Look up a cell by name.

    Args:
        name: Cell name; see :data:`CELLS`.

    Returns:
        The cell's :class:`CellSpec`.

    Raises:
        ValueError: If the name is not a known cell.
    """
    if name not in CELLS:
        raise ValueError(f"unknown ablation cell {name!r}; choose from {list(CELL_ORDER)}")
    return CELLS[name]
