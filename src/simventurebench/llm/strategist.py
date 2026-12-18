"""Phase 7: nightly StrategyReviser — the structured-strategy meta-controller.

Once per room per day, a cloud LLM (OpenAI or Anthropic) reviews yesterday's
deterministic KPIs, a rule-free time-of-day telemetry breakdown, a short KPI
history, and the current rule table, then returns an improved-or-unchanged
:class:`VentilationStrategy`. The controller runs that table in pure Python all
next day — so the whole experiment costs only ~(rooms × days) cloud calls with
zero daytime latency.

Because the simulator returns ground-truth KPIs, the model interprets objective
numbers (not its own opinion) — the same "simulator is the independent critic"
property the Phase 6 reflectors rely on. The reviser therefore mirrors
``LLMReflector`` (Agno agent + structured output) but wraps a cloud model and
outputs a strategy instead of lessons.
"""
from __future__ import annotations

import threading
from collections import Counter
from typing import Any

from agno.agent import Agent

from simventurebench.analysis.kpi import ROOM_VOLUMES
from simventurebench.llm.interaction_logger import FAILURE_REASONS_SHOWN
from simventurebench.llm.pid_tuner import prompt_room_name
from simventurebench.llm.providers import build_model
from simventurebench.llm.prompts import (
    PHASE7_STRATEGY_SYSTEM_PROMPT,
    PHASE7_STRATEGY_USER_TEMPLATE,
)
from simventurebench.llm.reflector import _format_buckets
from simventurebench.llm.schemas import StrategyReply, VentilationStrategy
from simventurebench.llm.strategy_controller import validate_strategy
from simventurebench.llm.utils import (
    _extract_metrics,
    describe_exception,
    describe_failed_run,
    run_failed,
)
from simventurebench.protocol.ventilation import CO2_OPERATING_TARGET, CO2_SCORING_LIMIT

# Operating band for the daily PEAK, as margins below the OPERATING TARGET. The band
# top sits close to the target (exploit headroom, minimise energy — the shared
# objective); the small cushion covers stochastic occupancy since the strategy is
# fixed for the day.
#
# ⚠️ All four margins are measured from CO2_OPERATING_TARGET, never from
# CO2_SCORING_LIMIT. Their comments previously documented the old limit frame
# (band top "790 ppm", hard-react "limit + 40" = 840) while the code had already
# migrated to the target — which left REVISION RULE 2 self-contradictory, telling the
# reviser to react above 740 and in the next breath that a peak just over 800 was
# acceptable.
_BAND_HIGH_MARGIN: float = 10.0   # band top    = target - 10 (e.g. 690 ppm)
_BAND_LOW_MARGIN: float = 80.0    # band bottom = target - 80 (e.g. 620 ppm)
# Compliance tolerance: since the strategy is fixed for the day, accept a rare/brief
# excursion rather than over-ventilating to guarantee zero breaches. React only above
# these thresholds — this trades a slightly higher exceedance for materially lower energy.
_TOLERATE_PCT_ABOVE: float = 5.0   # % of working time above the TARGET that is acceptable
_HARD_REACT_MARGIN: float = 40.0   # react firmly only when the peak exceeds target + this
#: Wasted ventilation (v7): air delivered while CO2 sits this far below the target bought
#: nothing. Share of the day's ventilation (ACH-weighted, so a constant 0.25 ACH trickle
#: counts) delivered below target - WASTE_MARGIN. Calibrated before any v7 run on the logs
#: of a development run of LLM-Rules: rooms 1 and 14 deliver 80-83 % of their air below
#: 800 ppm, rooms 6 and 9 7-12 %.
WASTE_MARGIN: float = 200.0
#: Share above which rule 3 must act -- inside the wide gap between the two groups above.
WASTE_TRIGGER_PCT: float = 50.0
#: Providers that get :class:`StrategyReply`: their structured output cannot express
#: ``time_overrides`` as a dict-of-lists (see TimeOverrideTables).
_EXPLICIT_SCHEMA_PROVIDERS: frozenset[str] = frozenset({"anthropic"})

_WASTE_CLAUSE = (
    "\n   Concretely: if more than {trigger:.0f}% of yesterday's ventilation was delivered while CO2 was below\n"
    "   {co2:.0f} ppm, that air bought nothing -- lower the ACH of the bands (and period overrides) whose CO2\n"
    "   stays below {co2:.0f} ppm, down to 0.0 where the room stays well below the target.")
_WASTE_LINE = "  ventilation delivered while CO2 < {co2:.0f} ppm = {share:.0f}% of yesterday's total\n"




def _format_strategy(strategy: VentilationStrategy) -> str:
    """Render a strategy's rule tables as text for the reviser prompt."""
    def render(rules) -> str:
        return "; ".join(f"CO2<={r.co2_ceiling:.0f}->{r.ach:.2f}" for r in rules)

    lines = [f"  base: {render(strategy.rules)}"]
    for label, rules in strategy.time_overrides.items():
        lines.append(f"  [{label}]: {render(rules)}")
    return "\n".join(lines)


def _peak_tag(max_co2: float, co2_target: float, co2_limit: float) -> str:
    """Tag a daily peak against BOTH thresholds.

    A two-state tag against the scored limit alone reports a 793 ppm day as
    ``[OK]`` even though it sits 93 ppm above the operating target that the
    revision rules are written in terms of. A development check measured the
    consequence: of six revision calls facing a peak above the hard-react
    threshold, the only one to change its rule table was the single call whose
    peak also cleared the scored limit.

    Args:
        max_co2:    Daily peak CO2 [ppm].
        co2_target: Operating target [ppm].
        co2_limit:  Scored limit [ppm].

    Returns:
        One of ``"[BREACH]"``, ``"[ABOVE TARGET]"``, ``"[OK]"``.
    """
    if max_co2 >= co2_limit:
        return "[BREACH]"
    if max_co2 > co2_target:
        return "[ABOVE TARGET]"
    return "[OK]"


def _format_history(history: list[dict[str, Any]]) -> str:
    """Render a short KPI history (list of compute_daily_kpis dicts)."""
    if not history:
        return "  (none yet — first day)"
    return "\n".join(
        f"  max CO2={h.get('max_co2_ppm', 0):.0f} ppm | "
        f"%>target={h.get('pct_time_above_target', 0):.1f}% | "
        f"%>limit={h.get('pct_time_above_limit', 0):.1f}% | "
        f"vent={h.get('vent_ach_h', 0):.3f} ACH·h"
        for h in history
    )


class StrategyReviser:
    """LLM meta-controller: revise a room's rule-based strategy once per day.

    Args:
        provider:    "lmstudio", "openrouter" or "anthropic".
        model_id:    Model ID (see providers.MODEL_REGISTRY).
        temperature: Sampling temperature (0.0 = deterministic).
        co2_limit:   Hard CO2 limit [ppm] -- scoring, breach tags and validation.
        co2_target:  Operating target [ppm] the strategy aims at.
        timeout:     Per-request timeout [s].
    """

    def __init__(
        self,
        provider: str,
        model_id: str,
        temperature: float = 0.0,
        co2_limit: float = CO2_SCORING_LIMIT,
        co2_target: float = CO2_OPERATING_TARGET,
        timeout: float = 120.0,
        waste_evidence: bool = True,
    ) -> None:
        self._model = build_model(provider, model_id, temperature=temperature, timeout=timeout)
        self._provider = provider
        self._model_id = model_id
        self._output_schema = (StrategyReply if provider in _EXPLICIT_SCHEMA_PROVIDERS
                               else VentilationStrategy)
        self._co2_limit = co2_limit
        self._co2_target = co2_target
        # v7: show the reviser its wasted ventilation. False reproduces the pre-v7 prompts exactly.
        self._waste_evidence = waste_evidence
        # Counters are mutated from simventurebench.llm.parallel.map_rooms worker threads once
        # the LLM-Rules runner runs its revision loop concurrently, and ``+=`` is a read-modify-write.
        # A lost increment on total_failures would understate the failure rate --
        # the one number to check before believing a KPI table.
        self._lock = threading.Lock()
        self.total_calls = 0
        self.total_failures = 0
        #: Why revisions failed, counted per reason -- printed by print_cost_summary.
        self.failure_reasons: Counter[str] = Counter()
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def revise(
        self, facts: dict[str, Any], current: VentilationStrategy
    ) -> VentilationStrategy:
        """Return an updated strategy for one room/day (or *current* unchanged).

        Args:
            facts:   {"day", "room_id", "kpis", "buckets", "history"}.
            current: The room's current strategy (returned on any failure).
        """
        instructions, prompt = self._compose(facts, current)
        agent = self._build_agent(instructions)
        with self._lock:
            self.total_calls += 1
        # Only the model call may fail into "keep the current strategy"; composing,
        # building, token accounting and validation are our code and must propagate.
        try:
            response = agent.run(prompt)
        except Exception as exc:  # noqa: BLE001 -- provider boundary; reason counted
            return self._keep_current(current, describe_exception(exc))
        self._accumulate_tokens(response)
        if run_failed(response, self._output_schema):
            return self._keep_current(current, describe_failed_run(response))
        new = response.content
        if isinstance(new, StrategyReply):
            new = new.to_strategy()
        new.room_id = current.room_id
        return validate_strategy(new, self._co2_limit)

    def _keep_current(self, current: VentilationStrategy, reason: str) -> VentilationStrategy:
        """Count a failed revision with its reason and return the unchanged strategy."""
        with self._lock:
            self.total_failures += 1
            self.failure_reasons[reason] += 1
        return current

    def print_cost_summary(self) -> None:
        """Print cumulative call and token usage to stdout."""
        failure_rate = (
            100.0 * self.total_failures / self.total_calls if self.total_calls else 0.0
        )
        print("\n── StrategyReviser summary ──")
        print(f"  Provider / model : {self._provider} / {self._model_id}")
        print(
            f"  Total calls      : {self.total_calls}  "
            f"(failures: {self.total_failures}, {failure_rate:.1f}%)"
        )
        for reason, count in self.failure_reasons.most_common(FAILURE_REASONS_SHOWN):
            print(f"  Failure ×{count:<7}: {reason}")
        print(f"  Input tokens     : {self.total_input_tokens:,}")
        print(f"  Output tokens    : {self.total_output_tokens:,}")

    def _build_agent(self, instructions: str) -> Agent:
        return Agent(
            model=self._model,
            instructions=instructions,
            output_schema=self._output_schema,
            use_json_mode=False,
            markdown=False,
            add_history_to_context=False,
            stream=False,
        )

    def _compose(
        self, facts: dict[str, Any], current: VentilationStrategy
    ) -> tuple[str, str]:
        room_id = facts["room_id"]
        kpis = facts.get("kpis", {})
        room_name = prompt_room_name(room_id)
        volume = ROOM_VOLUMES[room_id]
        max_co2 = kpis.get("max_co2_ppm", 0.0)

        instructions = PHASE7_STRATEGY_SYSTEM_PROMPT.format(
            co2_limit=self._co2_limit,
            co2_target=self._co2_target,
            band_low=self._co2_target - _BAND_LOW_MARGIN,
            band_high=self._co2_target - _BAND_HIGH_MARGIN,
            hard_react=self._co2_target + _HARD_REACT_MARGIN,
            tolerate_pct=_TOLERATE_PCT_ABOVE,
            room_id=room_id,
            waste_clause=(_WASTE_CLAUSE.format(trigger=WASTE_TRIGGER_PCT, co2=self._co2_target - WASTE_MARGIN)
                          if self._waste_evidence else ""),
        )
        prompt = PHASE7_STRATEGY_USER_TEMPLATE.format(
            room_id=room_id,
            room_name=room_name,
            volume=volume,
            day=facts.get("day", 0),
            max_co2_ppm=max_co2,
            breach_tag=_peak_tag(max_co2, self._co2_target, self._co2_limit),
            mean_co2_ppm=kpis.get("mean_co2_ppm", 0.0),
            pct_time_above_target=kpis.get("pct_time_above_target", 0.0),
            pct_time_above_limit=kpis.get("pct_time_above_limit", 0.0),
            vent_ach_h=kpis.get("vent_ach_h", 0.0),
            waste_line=(_WASTE_LINE.format(co2=self._co2_target - WASTE_MARGIN,
                                           share=kpis.get("pct_vent_wasted", 0.0))
                        if self._waste_evidence else ""),
            buckets=_format_buckets(facts.get("buckets", [])),
            history=_format_history(facts.get("history", [])),
            strategy=_format_strategy(current),
        )
        return instructions, prompt

    def _accumulate_tokens(self, response: Any) -> None:
        metrics = _extract_metrics(response)
        if metrics:
            with self._lock:
                self.total_input_tokens += metrics.get("input_tokens", 0) or 0
                self.total_output_tokens += metrics.get("output_tokens", 0) or 0
