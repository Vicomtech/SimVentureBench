"""JSONL logger for LLM controller interactions.

Records one entry per LLM call with the exact prompt, raw and final ACH
output, call success flag, and Agno RunMetrics (token counts, latency).

Usage::

    logger = LLMInteractionLogger()

    vent = controller(sim.co2)
    if controller.last_interaction:
        logger.record(day=day, room=ROOM, minute=sim.time_of_day,
                      **controller.last_interaction)

    logger.save(str(paths.RESULTS / "llm_basic"), prefix="llm_basic_")
    logger.print_summary()

Output file: ``{output_dir}/{prefix}interactions.jsonl``

Each line is a self-contained JSON object::

    {
        "day": 0, "room": 1, "minute": 480,
        "prompt": "CO2: 421 ppm | Current ACH: 0.25",
        "ach_raw": 0.25, "ach_final": 0.25,
        "success": true,
        "metrics": {
            "input_tokens": 312, "output_tokens": 8, "total_tokens": 320,
            "reasoning_tokens": 0, "duration_s": 2.41,
            "time_to_first_token_s": null, "cost": null
        }
    }
"""
from __future__ import annotations

from simventurebench import paths
import json
from collections import Counter
from pathlib import Path
from typing import Any

#: Distinct failure reasons printed in the summary, most frequent first.
FAILURE_REASONS_SHOWN: int = 5


class LLMInteractionLogger:
    """Collects and persists per-step LLM interaction records as JSONL."""

    def __init__(self) -> None:
        self._records: list[dict[str, Any]] = []

    def record(
        self,
        *,
        day: int,
        room: int,
        minute: int,
        prompt: str,
        ach_raw: float | None,
        ach_final: float,
        success: bool,
        metrics: dict[str, Any] | None,
        trend: float | None = None,
        time_label: str | None = None,
        forecasts: list[dict] | None = None,
        tool_calls: int | None = None,
        error: str | None = None,
    ) -> None:
        """Append one interaction record.

        Args:
            day:        Simulated day index.
            room:       Room ID.
            minute:     Minute within the day (sim.time_of_day after step).
            prompt:     Exact prompt string sent to the LLM.
            ach_raw:    ACH value returned by the LLM before discretisation.
                        None when the call failed.
            ach_final:  ACH value after discretise_ach() and clamping.
            success:    False when the call raised an exception or returned
                        an unexpected type (controller fell back to hold).
            metrics:    Dict extracted from Agno RunMetrics, or None on failure.
            trend:      CO2 trend in ppm/min (Phase 2+). None if not available.
            time_label: Time-of-day category (Phase 2+). None if not available.
            forecasts:  Candidate evaluations from Approach A (Phase 3+). None otherwise.
            tool_calls: Number of tool calls made during Approach B ReAct (Phase 3+). None otherwise.
            error:      Why a failed call failed (status/exception and message). None on success.
        """
        record_dict = {
            "day": day,
            "room": room,
            "minute": minute,
            "prompt": prompt,
            "ach_raw": ach_raw,
            "ach_final": ach_final,
            "success": success,
            "metrics": metrics,
        }
        if trend is not None:
            record_dict["trend"] = trend
        if time_label is not None:
            record_dict["time_label"] = time_label
        if forecasts is not None:
            record_dict["forecasts"] = forecasts
        if tool_calls is not None:
            record_dict["tool_calls"] = tool_calls
        if error is not None:
            record_dict["error"] = error
        self._records.append(record_dict)

    def save(self, output_dir: str | Path, prefix: str = "") -> None:
        """Write all records to a JSONL file.

        Args:
            output_dir: Directory to write into (created if absent).
            prefix:     Optional filename prefix.  ``"llm_basic_"`` produces
                        ``llm_basic_interactions.jsonl``.
        """
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        out_file = path / f"{prefix}interactions.jsonl"
        with out_file.open("w", encoding="utf-8") as fh:
            for record in self._records:
                fh.write(json.dumps(record) + "\n")

    def print_summary(self) -> None:
        """Print aggregate token usage and latency statistics to stdout."""
        if not self._records:
            print("\n── LLM interaction log: no records.")
            return

        total    = len(self._records)
        failures = sum(1 for r in self._records if not r["success"])
        m_list   = [r["metrics"] for r in self._records if r["metrics"]]

        in_tok   = sum(m["input_tokens"]  for m in m_list)
        out_tok  = sum(m["output_tokens"] for m in m_list)
        tot_tok  = sum(m["total_tokens"]  for m in m_list)

        durations = [m["duration_s"] for m in m_list if m["duration_s"] is not None]
        avg_dur   = sum(durations) / len(durations) if durations else None

        failure_rate = 100.0 * failures / total if total > 0 else 0.0

        print("\n── LLM interaction summary ──")
        print(f"  Total calls    : {total}  (failures: {failures}, rate: {failure_rate:.1f}%)")
        print(f"  Input tokens   : {in_tok:,}")
        print(f"  Output tokens  : {out_tok:,}")
        print(f"  Total tokens   : {tot_tok:,}")
        if avg_dur is not None:
            print(f"  Avg latency    : {avg_dur:.2f} s/call")
        reasons = Counter(r.get("error", "unrecorded") for r in self._records if not r["success"])
        for reason, count in reasons.most_common(FAILURE_REASONS_SHOWN):
            print(f"  Failure ×{count:<5}: {reason}")
