"""LLM-based PID gain tuner for multi-room CO2 ventilation control.

The tuner is called once per room at the end of each simulated day.  It
receives today's KPIs, the current PI parameters, and a history of up to
HISTORY_DEPTH previous days.  It returns updated **absolute** parameters --
proportional gain magnitude |Kp| and integral time constant tau_i -- and a brief
reasoning string.  It searches the same box as the classical sweep
(``simventurebench.controllers.pid_controller.KP_MAGNITUDE_BOUNDS`` / ``TAU_I_BOUNDS_MIN``), which is what
makes the comparison with that sweep one of search *strategy* rather than of reachable space.

Supports the providers of :mod:`simventurebench.llm.providers`: LM Studio and
OpenRouter through the OpenAI-compatible client, Anthropic through its own.

Cost tracking: cumulative token counts and USD cost are accumulated on the
PIDTuner instance and can be printed at the end of an experiment.

Usage::

    from simventurebench.llm.pid_tuner import PIDTuner, TuningOutcome

    tuner = PIDTuner(provider="lmstudio", model_id="ministral-3-8b-instruct-2512@q4_k_m")

    outcome = tuner.tune_room(
        room=1,
        day=3,
        day_kpis={"max_co2_ppm": 847, "mean_co2_ppm": 612, ...},
        current_gains={"kp_magnitude": 0.0211, "tau_i_min": 40.0},
        history=[...],   # list of dicts from previous days
    )
    # outcome.gains  → {"kp_magnitude": 0.0243, "tau_i_min": 34.0}
    # outcome.reasoning → "CO2 peaked at 847 ppm; increase Kp..."
    # outcome.tokens  → {"input": 420, "output": 85, "total": 505}
    # outcome.cost_usd → 0.0012
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from simventurebench.analysis.kpi import ROOM_VOLUMES
from simventurebench.llm.schemas import PIDTuningResult
from simventurebench.controllers.pid_controller import (
    KP_MAGNITUDE_BOUNDS,
    TAU_I_BOUNDS_MIN,
    simc_pi_gains,
)
from simventurebench.llm.providers import (
    build_anthropic_client,
    build_openai_compatible_client,
    call_cost_usd,
    json_schema_response_format,
    served_upstream,
)
from simventurebench.protocol.building import ROOM_DESIGN
from simventurebench.protocol.ventilation import CONTROL_INTERVAL_MIN, CO2_OPERATING_TARGET, CO2_SCORING_LIMIT

#: The recorded LLM-Tuner and LLM-Rules prompts named each room as the building file
#: does, except room 14: they said "lunch_room" where the file says "lunch". Kept, so
#: the released code sends the prompts that were run.
_PROMPT_NAME_OVERRIDES: dict[int, str] = {14: "lunch_room"}


def prompt_room_name(room: int) -> str:
    """The room's name as the LLM-Tuner and LLM-Rules prompts print it."""
    return _PROMPT_NAME_OVERRIDES.get(room, ROOM_DESIGN[room].name)


# The derived starting point, shown to the tuner as day 0's parameters. Not a
# "default to scale": the tuner emits absolute values and may leave it entirely.
_SEED_KP, _SEED_KI, _SEED_KD = simc_pi_gains()
_SEED_KP_MAGNITUDE: float = -_SEED_KP
_SEED_TAU_I_MIN: float = _SEED_KP / _SEED_KI

#: Search box — the PID gain grid's pre-registered bounds, shared with the classical sweep
#: so the two methods search the *same space* (see pid_controller.KP_MAGNITUDE_BOUNDS).
KP_MAGNITUDE_MIN, KP_MAGNITUDE_MAX = KP_MAGNITUDE_BOUNDS
TAU_I_MIN_MIN, TAU_I_MIN_MAX = TAU_I_BOUNDS_MIN

MAX_DAILY_CHANGE: float = 0.15   # max relative change per parameter per day (15 %)

#: Nyquist line for the control interval: below 2*h the discrete integrator moves
#: more per step than the whole proportional term. Inside the box on purpose —
#: shown to nobody, and reported afterwards if the tuner goes there.
NYQUIST_TAU_I_MIN: float = 2.0 * CONTROL_INTERVAL_MIN

# The tuner no longer invents its own margin: it tunes toward the same
# operating target every other arm tracks (simventurebench.protocol.ventilation).
_CO2_TARGET = CO2_OPERATING_TARGET

# Version of the system prompt and user message below, recorded in every tracker row.
# v1 (2026-04-13): scale factors on fixed gains, the tuner's own 750 ppm margin.
# v2 (2026-08-23): tunes toward the shared operating target (setpoint decoupling).
# v3 (2026-08-25): absolute (|Kp|, tau_i) in the gain grid's search box, day 0 at the SIMC gains.
#     The step limit of 2026-09-25 is enforced in code (validate_gains); the text is unchanged.
TUNER_PROMPT_VERSION = "v3"

_SYSTEM_PROMPT = f"""\
You are a PID gain tuner for a CO2-to-ventilation control system in an office building.

CONTROL PROBLEM:
- Each room has a PI controller that sets mechanical ventilation (ACH) from CO2.
- Control law: output = Kp*e + Ki*∫e dt, where e = setpoint - CO2, and
  Ki = Kp / tau_i.  Both gains are NEGATIVE: when CO2 > setpoint, e < 0, so a
  negative Kp makes output > 0 and ventilation increases.
- You choose the magnitude |Kp| and the integral time constant tau_i. The signs
  and Ki are derived for you.
- Setpoint: {CO2_OPERATING_TARGET:.0f} ppm (fixed) -- the shared operating target.
- The controller runs once every {CONTROL_INTERVAL_MIN:.0f} minutes.
- Mechanical ACH output is clamped to [0.0, 4.0] and discretised to 0.25 steps.

WHAT THE TWO PARAMETERS DO:
- |Kp| sets the immediate response to how far CO2 is from the setpoint. Raising
  it acts faster on a sudden occupancy rise, at the cost of more ventilation.
- tau_i sets how fast accumulated error is worked off. A SHORT tau_i removes
  steady-state offset quickly; a LONG tau_i leaves the controller closer to
  proportional-only, which holds a persistent offset above the setpoint.

STARTING POINT (day 0): |Kp|={_SEED_KP_MAGNITUDE:.6f}, tau_i={_SEED_TAU_I_MIN:.1f} min.
You are free to move away from it.

PRIMARY OBJECTIVE: Keep CO2 reliably below {CO2_SCORING_LIMIT:.0f} ppm. Energy saving is secondary.
OPERATING TARGET: Aim for max CO2 around {CO2_OPERATING_TARGET:.0f} ppm, not right at the limit.

TUNING RULES:
1. If CO2 breached {CO2_SCORING_LIMIT:.0f} ppm today, act to recover compliance.
2. If max CO2 was well below {CO2_OPERATING_TARGET:.0f} ppm with high ventilation, ease off modestly.
   If max CO2 was between {CO2_OPERATING_TARGET:.0f} and {CO2_SCORING_LIMIT:.0f} ppm with no breach, hold UNCHANGED.
3. Limit change per day to at most {MAX_DAILY_CHANGE*100:.0f}% in either parameter.
4. Prefer adjusting |Kp| first (fastest effect). If |Kp| alone has not fixed
   breaches after multiple days, also shorten tau_i.
5. STABILITY FIRST: If the parameters have been oscillating (alternating up/down
   over recent days), output the SAME values unchanged. Breaking the cycle is
   more important than marginal savings.
6. CONVERGENCE GOAL: Once compliant for several consecutive days, keep the
   parameters UNCHANGED. A stable working point is the target.

RANGES (values outside are clamped):
- |Kp|  in [{KP_MAGNITUDE_MIN}, {KP_MAGNITUDE_MAX}] ACH/ppm
- tau_i in [{TAU_I_MIN_MIN:.0f}, {TAU_I_MIN_MAX:.0f}] minutes

OUTPUT: A JSON object with keys: kp_magnitude, tau_i_min (floats), reasoning (string, <=200 chars).
"""


@dataclass
class TuningOutcome:
    """Result of one LLM tuning call for one room."""
    room: int
    day: int
    gains: dict[str, float]          # {"kp_magnitude": float, "tau_i_min": float}
    reasoning: str
    tokens: dict[str, int]           # {"input": int, "output": int, "total": int}
    cost_usd: float
    latency_s: float
    success: bool
    prompt_user: str                 # stored for tuning_log.jsonl
    raw_response: str                # raw LLM text before parsing


@dataclass
class PIDTuner:
    """LLM agent that tunes PI parameters once per room per day.

    Args:
        provider:    Any provider in simventurebench.llm.providers.PROVIDERS -- "lmstudio",
                     "openrouter" or "anthropic".
        model_id:    Provider-specific id, resolved via providers.resolve_model_id().
        temperature: Sampling temperature (0.0 = deterministic).
        co2_limit:   Hard CO2 limit [ppm] the run is scored against.
    """

    provider: str
    model_id: str
    temperature: float = 0.0
    co2_limit: float = CO2_SCORING_LIMIT

    # Accumulated across all tune_room calls
    total_input_tokens: int = field(default=0, init=False)
    total_output_tokens: int = field(default=0, init=False)
    total_cost_usd: float = field(default=0.0, init=False)
    total_calls: int = field(default=0, init=False)
    total_failures: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self._client = _build_client(self.provider)

    # ── Public interface ─────────────────────────────────────────────────────

    def tune_room(
        self,
        room: int,
        day: int,
        day_kpis: dict[str, float],
        current_gains: dict[str, float],
        history: list[dict[str, Any]],
        oscillation_hint: str = "",
    ) -> TuningOutcome:
        """Call the LLM to produce updated PI parameters for one room.

        Args:
            room:             Room ID.
            day:              Current simulation day index.
            day_kpis:         KPI dict from compute_daily_kpis() for today.
            current_gains:    {"kp_magnitude": float, "tau_i_min": float}.
            history:          List of past-day dicts (each has "day", "gains",
                              "max_co2_ppm", "pct_time_above_limit", "vent_ach_h").
                              Most recent first, up to HISTORY_DEPTH entries.
            oscillation_hint: Optional warning string injected into the user
                              message when oscillation is detected externally.

        Returns:
            TuningOutcome with validated gains and cost/token metadata.
        """
        user_msg = _build_user_message(room, day, day_kpis, current_gains, history, oscillation_hint)
        t0 = time.perf_counter()

        try:
            raw, tokens, cost = self._call_llm(user_msg)
            result = _parse_response(raw)
            gains = validate_gains({"kp_magnitude": result.kp_magnitude,
                                    "tau_i_min": result.tau_i_min}, current_gains)
            success = True
            reasoning = result.reasoning
        except Exception as exc:
            raw = str(exc)
            tokens = {"input": 0, "output": 0, "total": 0}
            cost = 0.0
            gains = current_gains.copy()
            success = False
            reasoning = f"[LLM call failed: {exc}]"
            self.total_failures += 1

        latency = time.perf_counter() - t0
        self.total_input_tokens += tokens["input"]
        self.total_output_tokens += tokens["output"]
        self.total_cost_usd += cost
        self.total_calls += 1

        return TuningOutcome(
            room=room,
            day=day,
            gains=gains,
            reasoning=reasoning,
            tokens=tokens,
            cost_usd=cost,
            latency_s=round(latency, 3),
            success=success,
            prompt_user=user_msg,
            raw_response=raw,
        )

    def print_cost_summary(self) -> None:
        """Print cumulative token usage and cost to stdout."""
        failure_rate = (
            100.0 * self.total_failures / self.total_calls
            if self.total_calls > 0
            else 0.0
        )
        print("\n── LLM PID Tuner cost summary ──")
        print(f"  Provider / model : {self.provider} / {self.model_id}")
        print(f"  Total calls      : {self.total_calls}  (failures: {self.total_failures}, {failure_rate:.1f}%)")
        print(f"  Input tokens     : {self.total_input_tokens:,}")
        print(f"  Output tokens    : {self.total_output_tokens:,}")
        print(f"  Total tokens     : {self.total_input_tokens + self.total_output_tokens:,}")
        print(f"  Estimated cost   : ${self.total_cost_usd:.4f} USD")

    # ── Private LLM call dispatch ────────────────────────────────────────────

    def _call_llm(
        self, user_msg: str
    ) -> tuple[str, dict[str, int], float]:
        """Dispatch to the correct provider and return (raw_text, tokens, cost)."""
        if self.provider == "anthropic":
            return self._call_anthropic(user_msg)
        return self._call_openai_style(user_msg)

    def _call_openai_style(
        self, user_msg: str
    ) -> tuple[str, dict[str, int], float]:
        """Call an OpenAI-compatible endpoint (LM Studio or OpenRouter)."""
        # Structured output, manual parse. LM Studio rejects json_object with
        # HTTP 400; that 400 used to be swallowed by
        # the caller's except-block into "hold current gains", so every LLM-Tuner
        # run on LM Studio would have tuned nothing and still written a full
        # KPI table. See simventurebench.llm.providers.json_schema_response_format.
        response_format = json_schema_response_format(PIDTuningResult)
        response = self._client.chat.completions.create(
            model=self.model_id,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            response_format=response_format,
            temperature=self.temperature,
        )
        raw = response.choices[0].message.content or ""
        usage = response.usage
        tokens = {
            "input": usage.prompt_tokens if usage else 0,
            "output": usage.completion_tokens if usage else 0,
            "total": usage.total_tokens if usage else 0,
        }
        # On OpenRouter the cost is not zero but is not counted here (no paper run
        # used the tuner on OpenRouter); providers.call_cost_usd() can supply it.
        cost = 0.0

        return raw, tokens, cost

    def _call_anthropic(
        self, user_msg: str
    ) -> tuple[str, dict[str, int], float]:
        """Call Anthropic using their native client with tool use for structured output."""
        schema = PIDTuningResult.model_json_schema()
        tool_def = {
            "name": "submit_pid_tuning",
            "description": "Submit tuned PI parameters for a room.",
            "input_schema": schema,
        }
        response = self._client.messages.create(
            model=self.model_id,
            max_tokens=512,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
            tools=[tool_def],
            tool_choice={"type": "tool", "name": "submit_pid_tuning"},
            temperature=self.temperature,
        )
        # Extract the tool use input block as raw JSON
        tool_block = next(
            (b for b in response.content if b.type == "tool_use"),
            None,
        )
        raw = json.dumps(tool_block.input) if tool_block else ""

        usage = response.usage
        tokens = {
            "input": usage.input_tokens if usage else 0,
            "output": usage.output_tokens if usage else 0,
            "total": (usage.input_tokens + usage.output_tokens) if usage else 0,
        }
        cost = _estimate_anthropic_cost(self.model_id, tokens)
        return raw, tokens, cost


# ── Module-level helpers ──────────────────────────────────────────────────────

@dataclass
class RandomProposer:
    """No-LLM control for the tuner: each proposal is a random step within the step limit.

    Called exactly where :class:`PIDTuner` would be, so the settling rule, the
    step limit and the box stay as they are and only the judgement is removed:
    each parameter moves by a factor drawn uniformly from ``1 +/- MAX_DAILY_CHANGE``,
    then :func:`validate_gains` applies the box. The generator is private (see
    :mod:`simventurebench.protocol.seeds`), and the runner calls rooms in a fixed order, so a seed
    reproduces a run exactly.

    Args:
        seed: Seed of the proposal stream.
    """

    seed: int
    provider: str = field(default="none", init=False)
    model_id: str = field(default="", init=False)
    total_calls: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng(self.seed)
        self.model_id = f"random-proposals-seed{self.seed}"

    def tune_room(self, room: int, day: int, day_kpis: dict[str, float],
                  current_gains: dict[str, float], history: list[dict[str, Any]],
                  oscillation_hint: str = "") -> TuningOutcome:
        """Propose a random bounded step from the current gains; the KPIs are ignored."""
        factors = 1.0 + self._rng.uniform(-MAX_DAILY_CHANGE, MAX_DAILY_CHANGE, size=2)
        proposal = {"kp_magnitude": current_gains["kp_magnitude"] * factors[0],
                    "tau_i_min": current_gains["tau_i_min"] * factors[1]}
        self.total_calls += 1
        return TuningOutcome(room=room, day=day, gains=validate_gains(proposal, current_gains),
                             reasoning="random proposal", tokens={"input": 0, "output": 0, "total": 0},
                             cost_usd=0.0, latency_s=0.0, success=True, prompt_user="",
                             raw_response=json.dumps({k: float(v) for k, v in proposal.items()}))

    def print_cost_summary(self) -> None:
        print(f"\n── Random proposals (no LLM), seed {self.seed}: {self.total_calls} proposals ──")


#: Readings of the prompt's tuning rules that :class:`RuleProposer` codes; fixed in
#: advance (2026-11-16), before the first run.
#: variant -> (ease step of rule 2, whether rule 6 holds the gains once compliant)
RULE_VARIANTS: dict[str, tuple[float, bool]] = {
    "ease-first": (MAX_DAILY_CHANGE / 2, False),
    "ease-first-full": (MAX_DAILY_CHANGE, False),
    "hold-first": (MAX_DAILY_CHANGE / 2, True),
}
RULE_EASE_BELOW_PPM: float = CO2_OPERATING_TARGET - 50.0  # "well below" the target (rule 2); our reading
RULE_STREAK: int = 2  # earlier days that, with today, make "multiple days" (rule 4) and "several" (rule 6)


@dataclass
class RuleProposer:
    """No-LLM control for the tuner: the tuning rules of the prompt, coded.

    Called exactly where :class:`PIDTuner` would be, with the same facts. Rule 1:
    after a breach |Kp| rises by the step limit; rule 4: on the third breach in a
    row tau_i is shortened as well; rule 5: unchanged when the runner flags an
    oscillation; rule 2: without a breach and with the day's maximum well below
    the target |Kp| is eased; rule 6 (only in the hold-first reading): unchanged
    once today and the two days before were without breach. Rule 3, the step
    limit, is applied by :func:`validate_gains` as for the LLM. "With high
    ventilation" (rule 2) has no reference value in the prompt and is not coded.

    Args:
        variant: A key of ``RULE_VARIANTS``.
    """

    variant: str
    provider: str = field(default="none", init=False)
    model_id: str = field(default="", init=False)
    total_calls: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self._ease_step, self._hold_when_compliant = RULE_VARIANTS[self.variant]
        self.model_id = f"coded-rules-{self.variant}"

    def tune_room(self, room: int, day: int, day_kpis: dict[str, float],
                  current_gains: dict[str, float], history: list[dict[str, Any]],
                  oscillation_hint: str = "") -> TuningOutcome:
        """Apply the coded rules to today's maximum and the most recent history entries."""
        breach = day_kpis["max_co2_ppm"] >= CO2_SCORING_LIMIT
        earlier = [h["max_co2_ppm"] >= CO2_SCORING_LIMIT for h in history[:RULE_STREAK]]
        streak_known = len(earlier) == RULE_STREAK
        proposal, reasoning = dict(current_gains), "hold"
        if oscillation_hint:
            reasoning = "rule 5: oscillation, hold"
        elif breach:
            proposal["kp_magnitude"] *= 1 + MAX_DAILY_CHANGE
            reasoning = "rule 1: breach, raise |Kp|"
            if streak_known and all(earlier):
                proposal["tau_i_min"] *= 1 - MAX_DAILY_CHANGE
                reasoning = "rules 1 and 4: third breach in a row, raise |Kp| and shorten tau_i"
        elif self._hold_when_compliant and streak_known and not any(earlier):
            reasoning = "rule 6: compliant for three days, hold"
        elif day_kpis["max_co2_ppm"] < RULE_EASE_BELOW_PPM:
            proposal["kp_magnitude"] *= 1 - self._ease_step
            reasoning = "rule 2: well below the target, ease |Kp|"
        self.total_calls += 1
        return TuningOutcome(room=room, day=day, gains=validate_gains(proposal, current_gains),
                             reasoning=reasoning, tokens={"input": 0, "output": 0, "total": 0},
                             cost_usd=0.0, latency_s=0.0, success=True, prompt_user="",
                             raw_response=json.dumps({k: float(v) for k, v in proposal.items()}))

    def print_cost_summary(self) -> None:
        print(f"\n── Coded rules (no LLM), {self.variant}: {self.total_calls} proposals ──")


def validate_gains(gains: dict[str, float],
                   current: dict[str, float] | None = None) -> dict[str, float]:
    """Clamp the tuner's PI parameters to the daily step limit, then the search box.

    The step limit (``MAX_DAILY_CHANGE``, rule 3 of the prompt) used to exist only
    in the prompt, and the model broke it while claiming to keep it -- room 6,
    day 42 of a development run: "increase |Kp| by ~49% ... (within 15% limit)". Enforced here
    against ``current`` (2026-09-25); without ``current`` only the box applies.

    Clamping rather than rejecting is deliberate: a model that asks for a value
    just outside the box has still expressed a direction, and refusing the whole
    call would lose the day's tuning entirely.  Anything clamped is visible in
    ``tuning_log.jsonl``, because the raw response is stored beside the accepted
    values -- so "the tuner kept pushing at the boundary" stays a reportable
    observation rather than a silent saturation.

    Args:
        gains: ``{"kp_magnitude": float, "tau_i_min": float}``.
        current: The gains in force today; each parameter may move at most
            ``MAX_DAILY_CHANGE`` of its current value.

    Returns:
        Clamped copy, same keys.
    """
    proposed = {key: float(gains[key]) for key in ("kp_magnitude", "tau_i_min")}
    if current is not None:
        proposed = {key: min(max(value, current[key] * (1 - MAX_DAILY_CHANGE)),
                             current[key] * (1 + MAX_DAILY_CHANGE))
                    for key, value in proposed.items()}
    return {
        "kp_magnitude": max(KP_MAGNITUDE_MIN, min(KP_MAGNITUDE_MAX, proposed["kp_magnitude"])),
        "tau_i_min": max(TAU_I_MIN_MIN, min(TAU_I_MIN_MAX, proposed["tau_i_min"])),
    }


def gains_to_pid_terms(gains: dict[str, float]) -> tuple[float, float, float]:
    """Convert the tuner's ``(|Kp|, tau_i)`` into ``(kp, ki, kd)``.

    Single place the sign convention and ``ki = kp / tau_i`` live, so the runner
    cannot apply them differently from the prompt's description.  ``kd`` is always
    0.0: this is a PI controller by construction, not a PID with a zeroed term.

    Args:
        gains: ``{"kp_magnitude": float, "tau_i_min": float}``.

    Returns:
        ``(kp, ki, kd)``, gains negative per ``error = setpoint - CO2``.
    """
    kp = -gains["kp_magnitude"]
    return kp, kp / gains["tau_i_min"], 0.0


def _parse_response(raw: str) -> PIDTuningResult:
    """Parse raw LLM text into a PIDTuningResult.

    Handles both plain JSON strings and OpenAI structured-output objects.
    """
    data = json.loads(raw)
    return PIDTuningResult.model_validate(data)


def _build_user_message(
    room: int,
    day: int,
    day_kpis: dict[str, float],
    current_gains: dict[str, float],
    history: list[dict[str, Any]],
    oscillation_hint: str = "",
) -> str:
    """Construct the user-turn message for one room/day tuning call."""
    room_name = prompt_room_name(room)
    volume_m3 = ROOM_VOLUMES[room]

    kp_actual, ki_actual, _ = gains_to_pid_terms(current_gains)

    lines = [
        f"ROOM {room} ({room_name}, {volume_m3:.1f} m³)  —  Day {day}",
        "",
        "Current PI parameters:",
        f"  |Kp|  = {current_gains['kp_magnitude']:.6f} ACH/ppm   (Kp={kp_actual:.6f})",
        f"  tau_i = {current_gains['tau_i_min']:.1f} min           (Ki={ki_actual:.8f})",
        "",
        "Today's performance:",
        f"  Mean CO₂         : {day_kpis.get('mean_co2_ppm', 0):.1f} ppm",
        f"  Max CO₂          : {day_kpis.get('max_co2_ppm', 0):.1f} ppm  {'[BREACH]' if day_kpis.get('max_co2_ppm', 0) >= CO2_SCORING_LIMIT else '[OK]'}",
        f"  Exceedance       : {day_kpis.get('exceedance_ppm_min', 0):.1f} ppm·min",
        f"  Time above limit : {day_kpis.get('pct_time_above_limit', 0):.2f}%",
        f"  Ventilation      : {day_kpis.get('vent_ach_h', 0):.3f} ACH·h",
    ]

    if history:
        lines += ["", "Parameter + KPI history (most recent first):"]
        header = f"  {'Day':>4}  {'|Kp|':>8}  {'tau_i':>6}  {'maxCO2':>7}  {'%>lim':>6}  {'vent':>6}"
        lines.append(header)
        for h in history:
            g = h["gains"]
            lines.append(
                f"  {h['day']:>4}  {g['kp_magnitude']:>8.6f}  {g['tau_i_min']:>6.1f}"
                f"  {h['max_co2_ppm']:>7.1f}  {h['pct_time_above_limit']:>6.2f}  {h['vent_ach_h']:>6.3f}"
            )

    if oscillation_hint:
        lines += ["", f"⚠ {oscillation_hint}"]
    lines += ["", "Output your tuning decision as JSON."]
    return "\n".join(lines)


def _build_client(provider: str) -> Any:
    """Build the raw SDK client for a provider (see :mod:`simventurebench.llm.providers`)."""
    if provider == "anthropic":
        return build_anthropic_client()
    return build_openai_compatible_client(provider)




# ── Cost estimation ────────────────────────────────────────────────────────────
# Prices per 1M tokens as of 2026-04 — update if pricing changes.

_ANTHROPIC_PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-4":     (15.00,  75.00),
    "claude-opus-4-5":   (15.00,  75.00),
    "claude-sonnet-4":   (3.00,   15.00),
    "claude-sonnet-4-5": (3.00,   15.00),
    "claude-haiku-4-5":  (0.80,   4.00),
}


def _estimate_anthropic_cost(model_id: str, tokens: dict[str, int]) -> float:
    for prefix, (price_in, price_out) in _ANTHROPIC_PRICES.items():
        if model_id.startswith(prefix):
            return (
                tokens["input"] * price_in / 1_000_000
                + tokens["output"] * price_out / 1_000_000
            )
    return 0.0
