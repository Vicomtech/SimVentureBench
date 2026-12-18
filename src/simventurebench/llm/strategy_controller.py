"""Phase 7: rule-based strategy controller (structured-strategy meta-controller).

The controller holds a :class:`VentilationStrategy` — a CO2-threshold breakpoint
table (with optional per-time-of-day overrides) — and evaluates it in pure Python
every timestep. There is NO LLM call during the day; the strategy is written once
per day at the day boundary by the StrategyReviser (see ``strategist.py``).

This is the structured-strategy sibling of the Phase 5 CodeAct idea: instead of
generating and executing arbitrary Python, the meta-controller emits a bounded,
trivially-validatable rule table. ``validate_strategy`` guarantees monotonic
thresholds, on-grid ACH, a mandatory high-CO2 catch-all, and a runtime safety
floor — no ``exec``/``importlib`` and no unvalidated code path.
"""
from __future__ import annotations

from typing import Any

from simventurebench.llm.base_controller import BaseLLMController
from simventurebench.llm.schemas import VentilationStrategy, VentRule
from simventurebench.llm.utils import _BUCKET_ORDER, _time_label
from simventurebench.protocol.ventilation import (
    CO2_SCORING_LIMIT,
    CO2_OUTDOOR_PPM,
    VENT_MAX,
    discretise_ach,
)

#: The inherited ladder's breakpoints and the frame they were written in
#: (outdoor 415 -> the then-current 800 ppm scoring limit). Only their POSITION in
#: that band is used; see :func:`_limit_frame_ppm`.
_LEGACY_CEILINGS: tuple[float, ...] = (550.0, 650.0, 725.0, 775.0)
_LEGACY_FRAME: tuple[float, float] = (415.0, 800.0)
_LADDER_ACH: tuple[float, ...] = (0.25, 1.00, 2.00, 3.00)

# Ventilation forced when CO2 breaches the limit, independent of any rule.
SAFETY_ACH: float = VENT_MAX
# Upper bound for the mandatory catch-all breakpoint [ppm].
_CEILING_MAX: float = 2000.0
# Valid time-of-day override labels (working-hours buckets from utils).
_VALID_LABELS: frozenset[str] = frozenset(_BUCKET_ORDER)


def evaluate_strategy(
    strategy: VentilationStrategy,
    co2: float,
    time_of_day: int,
    co2_limit: float = CO2_SCORING_LIMIT,
) -> float:
    """Evaluate a (validated) strategy for one CO2 reading.

    Uses the time-of-day override table when one exists for the current period,
    otherwise the base table. Applies the hard safety floor when CO2 breaches the
    limit, then snaps to the ACH grid.

    Args:
        strategy:    A strategy already cleaned by :func:`validate_strategy`.
        co2:         Current room CO2 concentration [ppm].
        time_of_day: Simulation minute (used to select a time override).
        co2_limit:   CO2 limit [ppm] for the safety floor.

    Returns:
        Mechanical ventilation rate [ACH], discretised and clamped.
    """
    table = strategy.time_overrides.get(_time_label(time_of_day)) or strategy.rules

    chosen = VENT_MAX
    for rule in table:  # tables are pre-sorted ascending by ceiling
        if co2 <= rule.co2_ceiling:
            chosen = rule.ach
            break

    if co2 >= co2_limit:  # hard safety floor, independent of any rule
        chosen = max(chosen, SAFETY_ACH)

    return discretise_ach(chosen)


def _clean_table(rules: list[VentRule]) -> list[VentRule]:
    """Sort ascending by ceiling, snap ACH to grid, clamp ceilings, enforce
    monotonic non-decreasing ACH, and guarantee a high-CO2 catch-all."""
    cleaned = sorted(rules, key=lambda r: r.co2_ceiling)
    for rule in cleaned:
        rule.ach = discretise_ach(rule.ach)
        rule.co2_ceiling = min(max(rule.co2_ceiling, CO2_OUTDOOR_PPM), _CEILING_MAX)
    # Higher CO2 must never get less ventilation than lower CO2.
    for i in range(1, len(cleaned)):
        cleaned[i].ach = max(cleaned[i].ach, cleaned[i - 1].ach)
    # Ensure a catch-all rule covering the highest CO2 at full ventilation.
    if not cleaned or cleaned[-1].co2_ceiling < _CEILING_MAX:
        cleaned.append(VentRule(co2_ceiling=_CEILING_MAX, ach=VENT_MAX))
    return cleaned


def validate_strategy(
    strategy: VentilationStrategy,
    co2_limit: float = CO2_SCORING_LIMIT,
) -> VentilationStrategy:
    """Return a cleaned copy-in-place of *strategy* safe to evaluate.

    Cleans the base table and every override table, and drops override tables
    keyed by an unknown time label. Never trusts raw model output.
    """
    strategy.rules = _clean_table(strategy.rules)
    strategy.time_overrides = {
        label: _clean_table(rules)
        for label, rules in strategy.time_overrides.items()
        if label in _VALID_LABELS and rules
    }
    return strategy


def _limit_frame_ppm(legacy_ceiling: float) -> float:
    """Re-hang a legacy ladder breakpoint on the current scoring limit.

    Args:
        legacy_ceiling: Breakpoint [ppm] as written in the outdoor -> 800 ppm frame.

    Returns:
        The same position in the outdoor -> :data:`CO2_SCORING_LIMIT` band [ppm].
    """
    fraction = (legacy_ceiling - _LEGACY_FRAME[0]) / (_LEGACY_FRAME[1] - _LEGACY_FRAME[0])
    return CO2_OUTDOOR_PPM + fraction * (CO2_SCORING_LIMIT - CO2_OUTDOOR_PPM)


def _default_strategy(room_id: int) -> VentilationStrategy:
    """Conservative, compliance-biased day-0 strategy (no LLM, no time overrides).

    This is the Meta arm's equivalent of the other arms' setpoint: it is what the
    reviser starts from and, under REVISION RULE 4 ("make SMALL changes"), what it
    only walks away from slowly -- so where it sits decides how much of the Meta
    arm's reported behaviour is the LLM's and how much is this table.

    ⚠️ Re-derived 2026-08-24. The inherited ladder was ``550/650/725/775`` -- a
    table from before the target/limit split that reached ``VENT_MAX`` only above
    775 ppm, i.e. **75 ppm above the operating target**, and handed out 3.0 ACH
    across 725-775 which is already an excursion. Measured consequence: on a 2-day
    probe rooms 6/9/14 peaked at 752-770 ppm with the actuator at 2.0-3.0 ACH and
    only 1.8-14.5 % of working hours at the 4.0 cap -- the arm was not saturated,
    it was simply told not to ramp until far above target.

    ⚠️ Re-framed 2026-09-18, after a development run of LLM-Rules. Each breakpoint
    keeps its position in the band it was written in, but that band ends at the *limit*, not
    at the target: 800 ppm was the scoring limit of the day, the level above which
    the ladder goes to ``VENT_MAX``. The fix above hung those fractions on the new operating
    target instead, which compressed the whole ladder ~200 ppm below where the
    inherited one sat and made the default -- not the LLM -- the Meta arm's result
    (in that run, 13.67 of 14.39 ACH-hours came from the day-0 table)::

        ceiling = 415 + f * (limit - 415),   f = (old_ceiling - 415) / (800 - 415)

        old, framed on the 1000 ppm target:  620 /  772 /  886 /  962
        now, framed on the 1215 ppm limit:   696 /  903 / 1059 / 1163

    Computed from the fractions rather than stored as literals, so the ladder
    follows the limit instead of going stale again.

    Args:
        room_id: Room the strategy belongs to.

    Returns:
        The validated day-0 strategy.
    """
    return validate_strategy(
        VentilationStrategy(
            room_id=room_id,
            rules=[
                VentRule(co2_ceiling=round(_limit_frame_ppm(old)), ach=ach)
                for old, ach in zip(_LEGACY_CEILINGS, _LADDER_ACH)
            ] + [VentRule(co2_ceiling=_CEILING_MAX, ach=VENT_MAX)],
            reasoning="conservative default (day 0)",
        )
    )


class StrategyController(BaseLLMController):
    """Phase 7: evaluates a rule-based ventilation strategy in pure Python.

    Drop-in for the run loop's ``controllers[r](co2, time_of_day=...)`` call. The
    strategy is held for the whole day and replaced only at the day boundary via
    :meth:`set_strategy`; there is no per-step LLM query.
    """

    def __init__(
        self,
        strategy: VentilationStrategy,
        co2_limit: float = CO2_SCORING_LIMIT,
    ) -> None:
        super().__init__(co2_limit=co2_limit)
        self._strategy = validate_strategy(strategy, co2_limit)

    @property
    def strategy(self) -> VentilationStrategy:
        """The current (validated) strategy."""
        return self._strategy

    def set_strategy(self, strategy: VentilationStrategy) -> None:
        """Validate and install a new strategy (called at each day boundary)."""
        self._strategy = validate_strategy(strategy, self._co2_limit)

    def __call__(self, co2: float, time_of_day: int = 0, **kwargs: Any) -> float:
        """Return mechanical ventilation ACH for the current CO2 and time."""
        self._current_ach = evaluate_strategy(
            self._strategy, co2, time_of_day, self._co2_limit
        )
        return self._current_ach
