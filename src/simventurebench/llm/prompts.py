"""System prompts and message templates for LLM controllers."""

from simventurebench.protocol.ventilation import (
    CO2_OPERATING_TARGET,
    CO2_SCORING_LIMIT,
    NATURAL_VENT_ACH,
    VENT_GRID,
)

# v3 (2026-08-23): setpoint decoupled from the scoring threshold -- prompts now
# carry both a co2_target (tracked) and a co2_limit (scored). Results produced
# under v2 are not comparable.
# v4 (2026-08-24): Phase-7 strategist re-framed onto the operating target. Under
# v3 its REVISION RULES were target-framed (react above target+40) while the KPI
# evidence it was shown was limit-framed ([OK] and %time>limit against 800), so a
# 793 ppm day arrived tagged compliant and the reviser held.
# ⚠️ PHASE2_SYSTEM_PROMPT and the reflector prompts are UNCHANGED from v3 -- only
# the Phase-7 suite moved. v3 Loop/Stateful results stay comparable to v4 ones.
# v5 (2026-09-25): the Phase-6 LLM reflector prompt only. It now states the
# actuator's range, asks for rule-only guidance, and reads what each lesson's
# window actually got -- in a development run the store ratcheted its advice to
# +20 ACH against a 4.0 actuator, and the controller retreated.
# Control and Phase-7 prompts are unchanged: v5 Stateful/Meta results stay
# comparable to v4; v5 Loop results are a different arm.
# v6 (2026-09-25): the reflector prompt without v5's actuator text. The leave-one-out
# decomposition found that text made the reflector write late CO2 triggers (room 9
# ~1009 vs ~820 ppm without it), while the store's range guard -- kept -- never had to
# refuse anything; replicated on days 0-9, validated on days 10-19.
# v7 (2026-09-25): the Phase-7 reviser only -- it now sees how much of yesterday's
# ventilation went to a room already well below the target, and rule 3 acts on it. In a
# development run its base schedules never relaxed: rooms 1 and 14 ran 4.9x and 7.0x the air they
# need, 80-83 % of it delivered below 800 ppm. Loop and Stateful prompts unchanged from v6.
PROMPT_VERSION = "v7"

_ACH_VALUES_STR = ", ".join(f"{ach:.2f}" for ach in VENT_GRID)

_BASE_SYSTEM_PROMPT = f"""\
You are a ventilation controller for a single room in an office building.
The room has a constant {NATURAL_VENT_ACH} ACH of natural ventilation; you control only the mechanical ventilation on top of that.

OBJECTIVE: Keep CO2 below {{co2_target:.0f}} ppm while using as little mechanical ventilation as possible.
{{co2_target:.0f}} ppm is your operating target. {{co2_limit:.0f}} ppm is the hard limit you are
scored against; the gap between them is a safety margin, not headroom to spend.

OUTPUT: A single mechanical ventilation rate in ACH (air changes per hour), chosen from:
{_ACH_VALUES_STR}
"""

# ── Phase 1: Stateless ───────────────────────────────────────────────────────

PHASE1_SYSTEM_PROMPT = _BASE_SYSTEM_PROMPT

PHASE1_USER_TEMPLATE = "CO2: {co2:.0f} ppm | Current ACH: {current_ach:.2f}"


# ── Phase 2: Stateful ────────────────────────────────────────────────────────

PHASE2_SYSTEM_PROMPT = _BASE_SYSTEM_PROMPT + """\
ADDITIONAL INPUTS:
- Trend [ppm/min]: CO2 rate of change (positive = rising, negative = falling). May be absent initially.
- Time: time-of-day category.

Use trend and time to anticipate CO2 changes and act proactively.
"""

PHASE2_USER_TEMPLATE_WITH_TREND = (
    "CO2: {co2:.0f} ppm | Trend: {trend:+.1f} ppm/min | "
    "Time: {time_label} | Current ACH: {current_ach:.2f}"
)

PHASE2_USER_TEMPLATE_NO_TREND = (
    "CO2: {co2:.0f} ppm | Time: {time_label} | Current ACH: {current_ach:.2f}"
)


def control_system_prompt(
    co2_target: float = CO2_OPERATING_TARGET,
    co2_limit: float = CO2_SCORING_LIMIT,
) -> str:
    """Return the Phase-2 control system prompt, formatted and ready to send.

    ``PHASE2_SYSTEM_PROMPT`` -- like every ``*_SYSTEM_PROMPT`` built on
    ``_BASE_SYSTEM_PROMPT`` -- is a **template**: it carries literal
    ``{co2_target:.0f}`` and ``{co2_limit:.0f}`` placeholders. Sending it
    unformatted tells the model its target is the string ``{co2_target:.0f}``.
    Every production controller formatted it correctly, but four development probes
    did not, so the first local-vs-hosted agreement of 42.2 %, the
    quantization comparison's 76.1 % and the CO2-band breakdown were all measured
    against a prompt the system never sends. (Determinism results are unaffected:
    a malformed prompt is still a *fixed* prompt.)

    This function exists so there is one named way to obtain a sendable control
    prompt, rather than a ``.format()`` call each caller can forget.

    Args:
        co2_target: Operating target [ppm] the controller is told to track.
        co2_limit: Hard limit [ppm] the run is scored against.

    Returns:
        The system prompt with every placeholder filled.
    """
    return PHASE2_SYSTEM_PROMPT.format(co2_limit=co2_limit, co2_target=co2_target)


# ── Phase 4: Adaptive (with injected past performance insights) ──────────────

PHASE4_SYSTEM_PROMPT = _BASE_SYSTEM_PROMPT + """\
ADDITIONAL INPUTS:
- Trend [ppm/min]: CO2 rate of change (positive = rising, negative = falling). May be absent initially.
- Time: time-of-day category.

Use trend and time to anticipate CO2 changes and act proactively.

PAST PERFORMANCE INSIGHTS:
The following rules were learned from observing previous days in this room.
When the stated condition matches the current situation, apply the recommended ACH.
These insights take priority over generic rules when conditions match.
"""

PHASE4_ADVICE_TEMPLATE = (
    "- [{time_window}] {condition}: set ACH = {recommended_ach:.2f}\n"
    "  (Reason: {reasoning})"
)

PHASE4_ADVICE_HEADER = "PAST PERFORMANCE INSIGHTS (from recent days):\n"
PHASE4_NO_ADVICE = "PAST PERFORMANCE INSIGHTS: None yet (first training day).\n"


# ── Phase 6: Lesson loop (controller side) ───────────────────────────────────

PHASE6_SYSTEM_PROMPT = _BASE_SYSTEM_PROMPT + """\
ADDITIONAL INPUTS:
- Trend [ppm/min]: CO2 rate of change (positive = rising, negative = falling). May be absent initially.
- Time: time-of-day category.

Use trend and time to anticipate CO2 changes and act proactively.

BALANCING CO2 AND ENERGY:
Any CO2 level below {co2_target:.0f} ppm is fully acceptable — you do NOT need to keep CO2 low. Let CO2
use the available headroom and sit close to (but under) {co2_target:.0f} ppm. Ventilating hard while CO2
is comfortably below {co2_target:.0f} ppm wastes energy: lower ACH whenever CO2 is well below the target
and not rising toward it. Raise ACH only to stop CO2 crossing {co2_target:.0f} ppm. A large margin below
{co2_target:.0f} ppm means you are over-ventilating.

LESSONS LEARNED:
The following lessons were distilled from this room's own performance on previous days.
They describe recurring situations and what to do differently. Apply a lesson when the
current situation matches its pattern; otherwise fall back to the general objective above.
"""

PHASE6_LESSON_HEADER = "LESSONS LEARNED (from previous days in this room):\n"
PHASE6_LESSON_TEMPLATE = "- {pattern}: {guidance}"
PHASE6_NO_LESSONS = "LESSONS LEARNED: None yet (no corroborated lessons).\n"


# ── Phase 6: Lesson loop (reflector / lesson-writer side) ────────────────────

#: The Loop's v5 changes, each switchable so they can be tested one at a time
#: (leave-one-out, 2026-09-25): the actuator's range stated in the reflector's prompt
#: (``range_prompt``) and enforced by the store (``range_guard``), the evidence the
#: reflector reads, rules-only guidance, and the store's ranking with a candidate pool.
#: ``range`` was one switch until the decomposition showed the prompt text makes the
#: triggers late while the guard never fired; the runs "without-range" had both off.
#: ``step_limit`` (store only; tested 2026-09-26, not adopted): a rewrite moves an existing rule
#: by at most one step per night instead of replacing it.
LOOP_FIXES: tuple[str, ...] = ("range_prompt", "range_guard", "evidence", "rules_only", "ranking", "step_limit")
ALL_LOOP_FIXES: frozenset[str] = frozenset(LOOP_FIXES)
#: The method of record (v6): every fix but the prompt's actuator text and the step limit.
METHOD_LOOP_FIXES: frozenset[str] = ALL_LOOP_FIXES - {"range_prompt", "step_limit"}

_REFLECT_INTRO = """\
You are a control engineer reviewing one day of a ventilation controller's performance
in a single office room. Your job is to distil concise, actionable LESSONS that will help
the controller do better on future days.

The room has constant natural ventilation; the controller adds mechanical ventilation (ACH)
to keep CO2 below the limit while using as little ventilation as possible.

You are given:
- The day's measured KPIs (ground truth from the simulation).
- The worst time windows observed (under-ventilation, over-ventilation, or late response).
"""
_REFLECT_ACTUATOR = """
THE ACTUATOR: mechanical ventilation is a setpoint from 0.0 to 4.0 ACH, in 0.25 steps.
Nothing above 4.0 ACH can be applied.
"""
#: Rule 2 by (range_prompt, rules_only): v4's wording when neither fix is on.
_REFLECT_GUIDANCE_RULE = {
    (False, False): "Each lesson must name a recurring PATTERN (situation, e.g. a time-of-day category) and\n"
                    "   concrete GUIDANCE (what to change), anchored to the observed KPI effect (kpi_delta).",
    (True, False): "Each lesson must name a recurring PATTERN (situation, e.g. a time-of-day category) and\n"
                   "   concrete GUIDANCE (what to change, as an absolute setpoint between 0.0 and 4.0 ACH),\n"
                   "   anchored to the observed KPI effect (kpi_delta).",
    (False, True): "Each lesson must name a recurring PATTERN (situation, e.g. a time-of-day category) and\n"
                   "   concrete GUIDANCE: a rule saying when (time window and/or CO2 level) and which\n"
                   "   setpoint to apply. Anchor it to the observed KPI effect (kpi_delta).",
    (True, True): "Each lesson must name a recurring PATTERN (situation, e.g. a time-of-day category) and\n"
                  "   concrete GUIDANCE: a rule saying when (time window and/or CO2 level) and which absolute\n"
                  "   setpoint, between 0.0 and 4.0 ACH, to apply. Anchor it to the observed KPI effect (kpi_delta).",
}
_REFLECT_RULES_ONLY = ("Guidance is the rule only: no history, justification or references to earlier days or\n"
                       "   lessons. The evidence you are shown is for your reasoning, not for the guidance text.")
_REFLECT_NOT_FOLLOWED = ("If the ACH applied in a lesson's window stayed below its setpoint, the lesson was not\n"
                         "   followed: do not raise the setpoint, make the rule clearer. If a lesson already asks for\n"
                         "   4.0 ACH and breaches persist, act earlier (a lower CO2 level or an earlier time), not higher.")


def reflect_system_prompt(fixes: frozenset[str] = METHOD_LOOP_FIXES) -> str:
    """The Phase-6 LLM reflector's system prompt with the given Loop fixes switched on.

    The default is the method of record (v6). With every fix on this is the v5 prompt;
    with none, exactly v4's (all pinned in tests/test_lesson_store_fixes.py).
    Placeholders: ``{max_lessons}``, ``{room_id}``.
    """
    prompt = _REFLECT_INTRO + ("- The lessons learned so far, each with what was actually applied in its time window yesterday.\n"
                               if "evidence" in fixes else "- The lessons learned so far.\n")
    if "range_prompt" in fixes:
        prompt += _REFLECT_ACTUATOR
    rules = ["Base every lesson strictly on the numbers provided. Do not invent problems.",
             _REFLECT_GUIDANCE_RULE[("range_prompt" in fixes, "rules_only" in fixes)],
             "Prefer refining or re-confirming an existing lesson over adding a near-duplicate; reuse\n"
             "   the same `pattern` string so it can be merged."]
    if "rules_only" in fixes:
        rules.append(_REFLECT_RULES_ONLY)
    if "evidence" in fixes:
        rules.append(_REFLECT_NOT_FOLLOWED)
    rules += ["Return at most {max_lessons} lessons. If the day was already good, return an empty list.",
              "Keep guidance under 140 characters. Set room_id to {room_id}."]
    return prompt + "\nRULES:\n" + "".join(f"{i}. {rule}\n" for i, rule in enumerate(rules, 1))


PHASE6_REFLECT_SYSTEM_PROMPT = reflect_system_prompt(METHOD_LOOP_FIXES)

PHASE6_REFLECT_USER_TEMPLATE = (
    "Day {day} KPIs:\n"
    "  max CO2 = {max_co2_ppm:.0f} ppm | mean CO2 = {mean_co2_ppm:.0f} ppm | "
    "%time>limit = {pct_time_above_limit:.1f}% | vent = {vent_ach_h:.3f} ACH·h\n"
    "Worst windows:\n{windows}\n"
    "Current lessons:\n{current_lessons}"
)


# ── Phase 6: Lesson loop (pure-LLM reflector — no rule engine) ────────────────
# Same task as the standard reflector, but the model is handed a raw time-of-day
# telemetry breakdown with NO pre-computed diagnosis: it must find the problem
# periods itself. Tests whether LLM reasoning alone (prompts only, no hand-built
# rule engine) suffices to write useful lessons.

PHASE6_REFLECT_PURE_SYSTEM_PROMPT = """\
You are a control engineer reviewing one day of a ventilation controller's performance
in a single office room. Your job is to distil concise, actionable LESSONS that will help
the controller do better on future days.

The room has constant natural ventilation; the controller adds mechanical ventilation (ACH)
to keep CO2 strictly below {co2_target:.0f} ppm while using as little mechanical ventilation
as possible.

You are given ONLY:
- The day's measured KPIs (ground truth).
- A time-of-day breakdown of the raw telemetry (mean/peak CO2 and mean ACH per period).
  No problems are pre-identified for you — diagnose them yourself from the numbers.
- The lessons learned so far.

RULES:
1. Base every lesson strictly on the numbers provided. Do not invent problems or thresholds.
2. A period is a HIGH-CO2 problem ONLY if its peak CO2 exceeds {co2_target:.0f} ppm. CO2 at or
   below {co2_target:.0f} ppm is acceptable — never call it a violation, and do not invent a
   stricter target than {co2_target:.0f} ppm.
3. A period WASTES ENERGY when CO2 stays well below {co2_target:.0f} ppm (CO2 near the ~415 ppm
   outdoor level means the room is essentially empty) yet mean ACH is not near zero. There,
   recommend lowering ACH toward 0.
4. Each lesson names a recurring PATTERN (use the period label, e.g. "lunch_peak overshoot") and
   concrete GUIDANCE (what to change), anchored to the observed effect (kpi_delta).
5. Prefer refining or re-confirming an existing lesson over adding a near-duplicate; reuse the
   same `pattern` string so it can be merged.
6. Return at most {max_lessons} lessons. If no period exceeded {co2_target:.0f} ppm and no
   ventilation was clearly wasted, return an empty list.
7. Keep guidance under 140 characters. Set room_id to {room_id}.
"""

PHASE6_REFLECT_PURE_USER_TEMPLATE = (
    "Day {day} performance (CO2 target = {co2_target:.0f} ppm, scored limit = {co2_limit:.0f} ppm):\n"
    "  max CO2 = {max_co2_ppm:.0f} ppm | mean CO2 = {mean_co2_ppm:.0f} ppm | "
    "%time>limit = {pct_time_above_limit:.1f}% | vent = {vent_ach_h:.3f} ACH·h\n"
    "Telemetry by time-of-day:\n{buckets}\n"
    "Current lessons:\n{current_lessons}"
)


# ── Phase 6 ablation: LLM evaluator (cell `llm_evaluator`) ───────────────────
# Separates H1 ("the failure signal must be COMPUTED") from H2 ("the problem is
# one agent judging itself"). Here a first LLM plays the role of the rule engine:
# it reads raw bucketed telemetry and emits the failure windows, which a second
# LLM then turns into lessons. If lessons stay sound, the necessity is about
# *separation of roles*; if they invert as in `pure_llm`, it is about
# *deterministic computation*.

PHASE6_EVAL_LLM_SYSTEM_PROMPT = """\
You are an evaluator for a ventilation controller in a single office room. You do
NOT write lessons and you do NOT control anything. Your only job is to read one
day of telemetry and report which time periods went wrong.

The controller adds mechanical ventilation (ACH) on top of constant natural
ventilation, and is meant to hold CO2 just below {co2_target:.0f} ppm while using as
little ventilation as possible.

Report a period when EITHER:
- UNDER-VENTILATION: its peak CO2 exceeded {co2_target:.0f} ppm; or
- OVER-VENTILATION: its CO2 stayed well below {co2_target:.0f} ppm (approaching the
  ~415 ppm outdoor level means the room was essentially empty) while mean ACH was
  not near zero.

For each period you report, give the recommended mechanical ACH for that period:
HIGHER than what was used for under-ventilation, LOWER for over-ventilation.
Base every entry strictly on the numbers given. Report nothing for a period that
was already well controlled, and return an empty list for a good day.
Set room_id to {room_id} and day to {day}.
"""

PHASE6_EVAL_LLM_USER_TEMPLATE = (
    "Day {day} KPIs:\n"
    "  max CO2 = {max_co2_ppm:.0f} ppm | mean CO2 = {mean_co2_ppm:.0f} ppm | "
    "%time>limit = {pct_time_above_limit:.1f}% | vent = {vent_ach_h:.3f} ACH·h\n"
    "Telemetry by time-of-day:\n{buckets}"
)


# ── Phase 7: Structured-strategy meta-controller (nightly strategy reviser) ──
# Once per room per day, a cloud LLM reviews yesterday's KPIs + telemetry and the
# current rule table, and returns an improved-or-unchanged VentilationStrategy.
# The controller then runs that table in pure Python all next day — zero LLM calls
# during the day. This is the structured, validatable sibling of Phase 5 CodeAct.

PHASE7_STRATEGY_SYSTEM_PROMPT = """\
You are a ventilation strategy designer for a single office room. Once per day you review
yesterday's performance and output a RULE-BASED control strategy that a controller will run
every few minutes the next day with NO further LLM calls.

The room has constant natural ventilation (0.35 ACH); the strategy sets the MECHANICAL
ventilation (ACH) added on top. Mechanical ACH is limited to [0.0, 4.0] and snapped to 0.25 steps.

OBJECTIVE: Keep CO2 below {co2_target:.0f} ppm during working hours (08:00-17:00) while using as
little mechanical ventilation as possible. This is the SAME objective the PID, MPC, stateful-LLM
and RL controllers optimise, and they all track the same {co2_target:.0f} ppm target: you are scored
on exceedance above {co2_limit:.0f} ppm and on total ventilation effort (ACH·h). So do NOT
over-ventilate — exploit the headroom and let CO2 run as high as is safe, close to the target. Because this strategy is FIXED for the whole day (no intra-day
correction), aim for a daily PEAK in the band {band_low:.0f}-{band_high:.0f} ppm — near the target,
with a small cushion for stochastic occupancy. A peak far below {band_low:.0f} ppm wastes energy.

PERFECT COMPLIANCE IS NOT THE GOAL. Energy and compliance matter equally. A rare, brief, small
excursion above {co2_target:.0f} ppm is an acceptable price for materially lower ventilation — do NOT
pre-commit to heavy ventilation just to cover the worst-case occupancy day. A hard safety rule
already forces MAXIMUM ventilation the instant CO2 reaches {co2_limit:.0f} ppm, so a true breach of
the scored limit self-corrects; you do not need to prevent every one. Over-ventilating to erase a
tiny, occasional excursion is exactly the mistake to avoid.

STRATEGY FORMAT (structured output):
- `rules`: a base table of breakpoints, each {{co2_ceiling, ach}}. At runtime the controller
  applies the `ach` of the FIRST rule whose `co2_ceiling` >= the current CO2 (rules are sorted
  ascending by `co2_ceiling`). The last rule is the catch-all for the highest CO2 and should use
  a high ACH.
- Higher CO2 must never receive less ventilation than lower CO2 (`ach` non-decreasing as
  `co2_ceiling` rises).
- `time_overrides`: OPTIONAL per-period tables that REPLACE the base table during one time-of-day
  period. Use these only for a predictable, recurring occupancy pattern — e.g. pre-ramping
  ventilation before a known midday peak in a lunch room. Valid period labels: early_morning,
  morning, pre_lunch, lunch_peak, afternoon, late_afternoon.
- `reasoning`: <=200 chars explaining any change.

REVISION RULES:
1. You are given the CURRENT strategy. Return it UNCHANGED when yesterday was a good balance: peak
   near the {band_low:.0f}-{band_high:.0f} ppm band with no large or sustained exceedance. Do not tinker.
2. REACT — lower ceilings and/or raise ACH in the offending period — ONLY for a real compliance
   problem, NOT for a minor overshoot:
   - peak > {hard_react:.0f} ppm (a large overshoot of the target), OR
   - more than ~{tolerate_pct:.0f}% of working time above {co2_target:.0f} ppm (a sustained excursion).
   A brief, small excursion (peak only a little above {co2_target:.0f} ppm for a few % of the day) is
   ACCEPTABLE — do NOT add ventilation for it. Note the safety rule does NOT cover this band: it
   fires only at {co2_limit:.0f} ppm, so an excursion above {co2_target:.0f} ppm is yours to manage.
3. SAVE ENERGY — raise ceilings and/or lower ACH — whenever the peak sits comfortably below
   ~{band_high:.0f} ppm, OR ventilation is high while any exceedance was small or rare. Energy
   savings matter as much as compliance; do not over-ventilate to chase a perfect record.{waste_clause}
4. Make SMALL changes. A single day's occupancy is stochastic, so one noisy day is mostly random
   variation — do not overreact. Use the KPI history to tell a recurring problem from noise.
5. Set room_id to {room_id}.
"""

PHASE7_STRATEGY_USER_TEMPLATE = (
    "Room {room_id} ({room_name}, {volume:.0f} m3) — planning strategy after Day {day}.\n"
    "\n"
    "Yesterday's KPIs:\n"
    "  max CO2 = {max_co2_ppm:.0f} ppm  {breach_tag}\n"
    "  mean CO2 = {mean_co2_ppm:.0f} ppm | %time>target = {pct_time_above_target:.1f}% | "
    "%time>limit = {pct_time_above_limit:.1f}% | vent = {vent_ach_h:.3f} ACH·h\n"
    "{waste_line}"
    "\n"
    "Telemetry by time-of-day:\n{buckets}\n"
    "\n"
    "Recent KPI history (older -> newer):\n{history}\n"
    "\n"
    "Current strategy:\n{strategy}\n"
    "\n"
    "Output an improved-or-unchanged strategy."
)


# ── Phase 3: Pseudo-MPC (pre-evaluated candidates, Approach A) ───────────────

PHASE3_PREEVAL_SYSTEM_PROMPT = _BASE_SYSTEM_PROMPT + """\
ADDITIONAL INPUTS:
- Trend [ppm/min]: CO2 rate of change (positive = rising, negative = falling). May be absent initially.
- Time: time-of-day category.
- Forecast table: CO2 level predicted in {minutes_ahead} minutes for each candidate ACH.
  The forecast already accounts for natural ventilation on top of the mechanical rate shown.

DECISION RULES:
1. From the forecast table, identify all candidate ACH values marked [OK] (forecast below {co2_target:.0f} ppm).
2. Choose the LOWEST [OK] candidate to minimise energy use.
3. If no candidate is [OK], choose the highest available ACH to limit the breach.
4. Never change ACH by more than 1.0 per step. If the best candidate exceeds this, pick the closest one within range.
5. Use trend and time context to anticipate changes: if CO2 is rising fast, prefer the next higher compliant option.
"""

PHASE3_PREEVAL_USER_TEMPLATE = (
    "CO2: {co2:.0f} ppm | Trend: {trend:+.1f} ppm/min | "
    "Time: {time_label} | Current ACH: {current_ach:.2f}\n"
    "Forecast in {minutes_ahead} min (avg occupancy ≈ {occupancy:.0f} people):\n"
    "{forecast_table}"
)

PHASE3_PREEVAL_USER_TEMPLATE_NO_TREND = (
    "CO2: {co2:.0f} ppm | Time: {time_label} | Current ACH: {current_ach:.2f}\n"
    "Forecast in {minutes_ahead} min (avg occupancy ≈ {occupancy:.0f} people):\n"
    "{forecast_table}"
)


# ── Phase 3: Pseudo-MPC (ReAct tool calling, Approach B) ────────────────────

PHASE3_REACT_SYSTEM_PROMPT = _BASE_SYSTEM_PROMPT + """\
ADDITIONAL INPUTS:
- Trend [ppm/min]: CO2 rate of change (positive = rising, negative = falling). May be absent initially.
- Time: time-of-day category.

AVAILABLE TOOL: forecast_co2(candidate_ach)
  Call this tool to estimate CO2 in {minutes_ahead} minutes for a given mechanical ACH value.
  The forecast already accounts for natural ventilation on top of the mechanical rate you provide.

DECISION PROCESS:
1. Call the tool with 3-4 candidate ACH values (e.g. current-0.5, current, current+0.5, current+1.0).
2. From the results, pick the LOWEST ACH whose forecast stays below {co2_target:.0f} ppm.
3. If no candidate stays below {co2_target:.0f} ppm, choose the highest available ACH.
4. Never change ACH by more than 1.0 per step. Stay within that range when picking candidates.
5. Use trend and time context to guide which candidates to test.

FINAL OUTPUT: After calling the tool(s), respond with ONLY this JSON (no markdown, no explanation):
{{"ach_rate": X.XX}}
"""

PHASE3_REACT_USER_TEMPLATE = (
    "CO2: {co2:.0f} ppm | Trend: {trend:+.1f} ppm/min | "
    "Time: {time_label} | Current ACH: {current_ach:.2f} | "
    "Room volume: {volume:.1f} m\u00b3"
)

PHASE3_REACT_USER_TEMPLATE_NO_TREND = (
    "CO2: {co2:.0f} ppm | Time: {time_label} | Current ACH: {current_ach:.2f} | "
    "Room volume: {volume:.1f} m\u00b3"
)
