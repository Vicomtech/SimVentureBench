"""Shared utilities for LLM-based ventilation controllers."""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from agno.run.base import RunStatus

from simventurebench.protocol.ventilation import WH_END, WH_START


@dataclass
class CallStats:
    """Call and failure counters for one nightly LLM component.

    The nightly chain degrades to "no advice" / "no lessons" on any exception,
    which is BEHAVIOURALLY IDENTICAL to a day that genuinely had nothing to
    report: a dead evaluator renders to the reflector as "(none -- day was
    within limits)". Without a counter, a 100 %-failed chain and a clean run
    produce indistinguishable artifacts, and the reflection ablation requires this rate to
    be reported separately for exactly that reason.

    Updated from :func:`simventurebench.llm.parallel.map_rooms` worker threads, so the
    counters are lock-guarded.
    """

    label: str
    calls: int = 0
    failures: int = 0
    first_error: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, error: str | None = None) -> None:
        """Record one completed call.

        Args:
            error: None on success; the error string when the call failed or
                returned an unusable response type.
        """
        with self._lock:
            self.calls += 1
            if error is not None:
                self.failures += 1
                if self.first_error is None:
                    self.first_error = error

    @property
    def failure_rate(self) -> float:
        """Fraction of calls that failed, or 0.0 before any call."""
        return self.failures / self.calls if self.calls else 0.0

    def summary(self) -> str:
        """One line for the run banner."""
        if not self.calls:
            return f"  {self.label:<16}: 0 calls (component never invoked)"
        line = (f"  {self.label:<16}: {self.calls} calls, "
                f"{self.failures} failed ({100 * self.failure_rate:.1f} %)")
        return line if not self.first_error else f"{line}\n{'':<20}first: {self.first_error}"

    def as_dict(self) -> dict[str, Any]:
        """Serialisable form for the run manifest."""
        return {
            "label": self.label,
            "calls": self.calls,
            "failures": self.failures,
            "failure_rate": round(self.failure_rate, 4),
            "first_error": self.first_error,
        }


def save_nightly_stats(output_dir: str | Path, *components: Any) -> None:
    """Write the nightly call counters into the run directory.

    Components without a ``stats`` attribute (the deterministic reflector and
    evaluator, which make no calls) are skipped.

    Args:
        output_dir: The run's results directory.
        *components: Reflector / evaluator instances, or None.
    """
    stats = [c.stats.as_dict() for c in components
             if c is not None and getattr(c, "stats", None) is not None]
    if not stats:
        return
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    (path / "nightly_calls.json").write_text(json.dumps(stats, indent=1))


def print_nightly_stats(*components: Any) -> None:
    """Print the nightly call counters, loudly if anything failed."""
    stats = [c.stats for c in components
             if c is not None and getattr(c, "stats", None) is not None]
    if not stats:
        return
    print("\n-- Nightly LLM calls --")
    for stat in stats:
        print(stat.summary())
    failed = sum(s.failures for s in stats)
    if failed:
        print(f"  🔴 {failed} nightly call(s) FAILED -- this run's lessons are "
              f"degraded, not clean. Do not report it as a result.")

# Chronological order of the time-of-day labels produced by _time_label.
_BUCKET_ORDER = [
    "early_morning", "morning", "pre_lunch", "lunch_peak", "afternoon", "late_afternoon",
]


def _time_label(time_of_day: int) -> str:
    """Map a simulation minute to a time-of-day label.

    Args:
        time_of_day: Simulation minute (0–1440, where WH_START=08:00, WH_END=17:00).

    Returns:
        A categorical time label.
    """
    if WH_START <= time_of_day < 540:
        return "early_morning"   # 08:00–09:00
    elif 540 <= time_of_day < 690:
        return "morning"         # 09:00–11:30
    elif 690 <= time_of_day < 720:
        return "pre_lunch"       # 11:30–12:00
    elif 720 <= time_of_day < 780:
        return "lunch_peak"      # 12:00–13:00
    elif 780 <= time_of_day < 960:
        return "afternoon"       # 13:00–16:00
    elif 960 <= time_of_day <= WH_END:
        return "late_afternoon"  # 16:00–17:00
    else:
        return "outside_hours"


def _extract_metrics(response: Any) -> dict[str, Any] | None:
    """Extract a flat, JSON-serialisable metrics dict from an Agno RunOutput.

    Returns None when no metrics are available (e.g. on parse failures).
    """
    m = getattr(response, "metrics", None)
    if m is None:
        return None
    return {
        "input_tokens":          getattr(m, "input_tokens",         0),
        "output_tokens":         getattr(m, "output_tokens",        0),
        "total_tokens":          getattr(m, "total_tokens",         0),
        "reasoning_tokens":      getattr(m, "reasoning_tokens",     0),
        "duration_s":            getattr(m, "duration",             None),
        "time_to_first_token_s": getattr(m, "time_to_first_token",  None),
        "cost":                  getattr(m, "cost",                 None),
    }


#: Characters of an error message kept in a failure record: enough to tell a timeout
#: from an HTTP 400 from a schema miss, short enough for one JSONL line per call.
ERROR_TEXT_LIMIT: int = 300


def run_failed(response: Any, expected_type: type) -> bool:
    """True when an agent run produced no usable output of ``expected_type``.

    agno catches provider and network exceptions inside ``Agent.run`` and *returns*
    a RunOutput with ``status = ERROR`` and the exception text as ``content`` -- it
    does not raise. An errored run is a failure even if its content happens to parse.
    """
    return (
        getattr(response, "status", None) == RunStatus.error
        or not isinstance(getattr(response, "content", None), expected_type)
    )


def describe_failed_run(response: Any) -> str:
    """Why a returned agent run is unusable: its status plus the start of its content."""
    status = getattr(response, "status", None)
    content = getattr(response, "content", None)
    status_text = getattr(status, "value", status)
    return f"{status_text}: {type(content).__name__}: {str(content)[:ERROR_TEXT_LIMIT]}"


def describe_exception(exc: BaseException) -> str:
    """Why an agent run raised instead of returning."""
    return f"raised {type(exc).__name__}: {str(exc)[:ERROR_TEXT_LIMIT]}"


def _build_interaction_record(
    *,
    prompt: str,
    ach_final: float,
    success: bool,
    response: Any | None = None,
    ach_raw: float | None = None,
    trend: float | None = None,
    time_label: str | None = None,
    forecasts: list[dict[str, Any]] | None = None,
    tool_calls: int | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """Create the canonical interaction payload stored by LLM controllers."""
    record: dict[str, Any] = {
        "prompt": prompt,
        "ach_raw": ach_raw,
        "ach_final": ach_final,
        "success": success,
        "metrics": _extract_metrics(response) if response is not None else None,
    }
    if trend is not None:
        record["trend"] = trend
    if time_label is not None:
        record["time_label"] = time_label
    if forecasts is not None:
        record["forecasts"] = forecasts
    if tool_calls is not None:
        record["tool_calls"] = tool_calls
    if error is not None:
        record["error"] = error
    return record


def bucketize_day(
    co2_wh: np.ndarray,
    ach_wh: np.ndarray,
    minutes_wh: np.ndarray,
) -> list[dict[str, Any]]:
    """Group a day's working-hours samples by time-of-day label.

    Used by the ``pure_llm`` reflector as a raw, rule-free telemetry summary:
    the LLM sees a per-period mean/peak CO2 and mean ACH and must diagnose which
    periods misbehaved itself. Bucketing reuses ``_time_label`` (a plain
    group-by-hour), so it carries no failure taxonomy or thresholds.

    Args:
        co2_wh:     Working-hours CO2 readings [ppm], 1-D array.
        ach_wh:     Working-hours mechanical ACH settings, 1-D array.
        minutes_wh: Simulation minute for each sample, 1-D array.

    Returns:
        Chronological list (by _BUCKET_ORDER) of non-empty buckets, each a dict
        with keys: ``label``, ``mean_co2``, ``peak_co2``, ``mean_ach``.
    """
    co2_wh = np.asarray(co2_wh, dtype=float)
    ach_wh = np.asarray(ach_wh, dtype=float)
    labels = np.array([_time_label(int(m)) for m in minutes_wh])

    buckets: list[dict[str, Any]] = []
    for label in _BUCKET_ORDER:
        mask = labels == label
        if not mask.any():
            continue
        buckets.append({
            "label":    label,
            "mean_co2": round(float(co2_wh[mask].mean()), 1),
            "peak_co2": round(float(co2_wh[mask].max()), 1),
            "mean_ach": round(float(ach_wh[mask].mean()), 2),
        })
    return buckets
