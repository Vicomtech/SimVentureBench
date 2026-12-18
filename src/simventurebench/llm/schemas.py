"""Pydantic models for LLM controller structured output."""
from pydantic import BaseModel, Field

from simventurebench.protocol.ventilation import VENT_GRID

_ACH_GRID_STR = ", ".join(f"{ach:.2f}" for ach in VENT_GRID)
REASONING_MAX_CHARS = 200


class ControlOutput(BaseModel):
    """Structured output from the LLM controller.

    Python-side discretisation and clamping ensure out-of-range or
    non-exact values are gracefully rounded to valid steps.
    """
    ach_rate: float = Field(
        description=(
            "Mechanical ventilation rate in ACH (air changes per hour). "
            f"Choose from: {_ACH_GRID_STR}"
        )
    )


class PIDTuningResult(BaseModel):
    """LLM output: tuned PID gain scale factors for one room.

    The tuner emits **absolute PI parameters**, not multipliers on a default.

    It used to emit ``(kp_scale, ki_scale, kd_scale)``.  That broke twice over
    once D0' derived the baseline: ``kd`` became 0, so ``kd_scale`` was a silently
    dead axis (``0.0 * anything``), and a "scale" on a derived default has no
    interpretation to report.  Worse, ``tau_i`` was only implicit as
    ``tau_i_default * kp_scale / ki_scale``, so the experiment could not report the
    one quantity **Q13** identified as the whole story.

    ``tau_i`` is now a first-class axis, in the same coordinates as SIMC, as
    Pistochini, and as D0's front -- so "the tuner converged to tau_i = 34 min" is
    a sentence the experiment can actually produce.  There is no derivative field:
    SIMC's first-order model prescribes PI, D0's sweep measured ``k_d`` irrelevant
    (mean |d%>800| 0.037 over 35 pairs), and Pistochini's controller is PI.
    """

    kp_magnitude: float = Field(
        description=(
            "Proportional gain magnitude |Kp| in ACH per ppm. Larger means a "
            "stronger immediate response to CO2 above the setpoint. "
            "Range [0.0032, 0.032]."
        )
    )
    tau_i_min: float = Field(
        description=(
            "Integral time constant in MINUTES. Smaller means the integral term "
            "acts faster, removing steady-state offset sooner but reacting more "
            "sluggishly to sudden occupancy changes. Range [8, 520]."
        )
    )
    reasoning: str = Field(
        description="Brief explanation of the tuning decision (max 200 chars).",
        max_length=200,
    )


class DailyAdvice(BaseModel):
    """Structured advice entry produced by the evaluator after each training day.

    Stored in SQLite and injected into the controller's system prompt at the
    start of the following day. The condition field makes advice conditional
    on observable state rather than purely time-based.
    """
    room_id: int
    day: int
    time_window: str
    condition: str
    recommended_ach: float
    reasoning: str = Field(max_length=120)


class DailyAdviceList(BaseModel):
    """Wrapper so an evaluator LLM can return several DailyAdvice entries at once."""

    advice: list[DailyAdvice] = Field(default_factory=list)


class Lesson(BaseModel):
    """A single operating lesson learned across days (Phase 6 lesson loop).

    Unlike DailyAdvice (a per-window recommended-ACH lookup), a lesson is a
    higher-level natural-language heuristic. Lessons accumulate in a markdown
    spine and are injected into the controller's system prompt; ``support``
    tracks how many days corroborate the lesson (see LessonStore).
    """
    room_id: int
    pattern: str = Field(description="Recurring situation, e.g. 'lunch_peak overshoot'.")
    guidance: str = Field(max_length=140, description="What to do differently next time.")
    support: int = Field(default=1, description="Number of days corroborating this lesson.")
    kpi_delta: float = Field(default=0.0, description="Effect size that motivated the lesson.")


class LessonList(BaseModel):
    """Structured-output wrapper for the reflector's lessons."""
    lessons: list[Lesson] = Field(
        default_factory=list,
        description="Lessons for this day; empty list when the day needs none.",
    )


class VentRule(BaseModel):
    """One breakpoint of a rule-based ventilation strategy (Phase 7).

    At runtime the controller applies ``ach`` for the first rule whose
    ``co2_ceiling`` is >= the current CO2 (rules sorted ascending by ceiling).
    """
    co2_ceiling: float = Field(
        description="Apply this rule while CO2 <= this value [ppm]."
    )
    ach: float = Field(
        description=(
            "Mechanical ventilation rate in ACH for this breakpoint. "
            f"Snapped to the 0.25 grid, clamped to [0, 4]: {_ACH_GRID_STR}"
        )
    )


class VentilationStrategy(BaseModel):
    """Per-room rule-based ventilation strategy (Phase 7 meta-controller).

    Written once per day by the StrategyReviser and evaluated in pure Python
    every timestep — no LLM calls during the day. The base ``rules`` table is a
    CO2-threshold policy; ``time_overrides`` optionally replaces it during a
    specific time-of-day period for proactive control (e.g. pre-ramping before a
    predictable lunch-room peak).
    """
    room_id: int
    rules: list[VentRule] = Field(
        description="Base breakpoints, ascending by co2_ceiling; last is the catch-all."
    )
    time_overrides: dict[str, list[VentRule]] = Field(
        default_factory=dict,
        description=(
            "Optional per-period breakpoint tables that replace the base table "
            "during that period. Keys must be time-of-day labels: early_morning, "
            "morning, pre_lunch, lunch_peak, afternoon, late_afternoon."
        ),
    )
    reasoning: str = Field(
        default="",
        max_length=REASONING_MAX_CHARS,
        description="Brief explanation of any change (<=200 chars).",
    )


class TimeOverrideTables(BaseModel):
    """``time_overrides`` with one explicit, optional table per time-of-day label.

    Anthropic's ``transform_schema`` rewrites a dict-of-lists to an object with no
    properties, so a model given :class:`VentilationStrategy` can only return
    ``time_overrides: {}`` -- every revision would silently wipe the overrides.
    Naming the labels keeps the JSON the model writes identical. Fields follow
    ``simventurebench.llm.utils._BUCKET_ORDER``; an empty list means no override.
    """
    early_morning: list[VentRule] = []
    morning: list[VentRule] = []
    pre_lunch: list[VentRule] = []
    lunch_peak: list[VentRule] = []
    afternoon: list[VentRule] = []
    late_afternoon: list[VentRule] = []


class StrategyReply(BaseModel):
    """:class:`VentilationStrategy` as a schema Anthropic structured output can express.

    ``reasoning`` has no ``max_length`` here: transform_schema would drop the limit
    to prose, and a longer reply would fail validation as a whole. It is cut to
    :data:`REASONING_MAX_CHARS` instead, the length the local grammar enforces.
    """
    room_id: int
    rules: list[VentRule] = Field(
        description="Base breakpoints, ascending by co2_ceiling; last is the catch-all."
    )
    time_overrides: TimeOverrideTables = Field(
        default_factory=TimeOverrideTables,
        description=(
            "Optional per-period breakpoint tables that replace the base table "
            "during that period. Leave a period empty to use the base table."
        ),
    )
    reasoning: str = Field(default="", description="Brief explanation of any change (<=200 chars).")

    def to_strategy(self) -> VentilationStrategy:
        """The equivalent :class:`VentilationStrategy`, without empty override tables."""
        return VentilationStrategy(
            room_id=self.room_id,
            rules=self.rules,
            time_overrides={label: rules for label, rules in self.time_overrides if rules},
            reasoning=self.reasoning[:REASONING_MAX_CHARS],
        )
