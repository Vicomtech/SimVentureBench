"""A language-model controller: a model picks the ventilation rate at every control step.

The controller fills in the paper's LLM-Step prompt (simventurebench.llm.prompts) and asks a
model for a rate, as the structured reply LLM-Step asks for: {"ach_rate": 0.25}. By default a
stand-in answers: a rule that replies like the model, so the example runs on the core install.
With --lmstudio it asks a model that LM Studio serves; that needs the llm install group and a
running server (docs/llm-serving.md).

    python examples/llm_controller.py                            # the stand-in, 2 days, seconds
    python examples/llm_controller.py --lmstudio ministral-8b    # a served model, 440 calls

A step-wise controller makes 55 calls per room and day, one after another: 440 for 2 days in
the four rooms, 22,000 for the protocol's 100 days (over 6 h at the paper's 1.03 s per call).
Without the structured reply a model answers in long prose, several seconds per call. When a
call fails or the reply holds no rate, the controller keeps its current rate and counts the
failure, as the paper's LLM-Step does. It is not LLM-Step itself, which calls the model
through agno. Nothing is written to disk.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import deque
from typing import Callable

import simventurebench as svb
from simventurebench.llm.prompts import (
    PHASE2_USER_TEMPLATE_NO_TREND,
    PHASE2_USER_TEMPLATE_WITH_TREND,
    control_system_prompt,
)
from simventurebench.protocol.ventilation import VENT_MAX, VENT_MIN

#: LLM-Step's trend: the change over the last three readings, 30 min [ppm/min].
TREND_READINGS = 3
#: LLM-Step's time-of-day labels: (first minute of the band, label).
TIME_BANDS = ((480, "early_morning"), (540, "morning"), (690, "pre_lunch"), (720, "lunch_peak"),
              (780, "afternoon"), (960, "late_afternoon"))
#: The stand-in's rule: no air below this reading, one more ACH per STAND_IN_PPM_PER_ACH above it.
STAND_IN_START_PPM = 700.0
STAND_IN_PPM_PER_ACH = 100.0
SHOWN = ["pct_time_above_limit", "air_vol_m3", "energy_kwh", "gap_vs_pid_derived", "p_holm"]

#: (system prompt, message) -> the model's reply.
Ask = Callable[[str, str], str]


def time_label(minute: int) -> str:
    """LLM-Step's label for a minute of the working day."""
    return [label for start, label in TIME_BANDS if minute >= start][-1]


def stand_in(system: str, message: str) -> str:
    """Reply like the model: more air the higher the CO2 in the message."""
    co2 = float(re.search(r"CO2: (\d+)", message).group(1))
    rate = (co2 - STAND_IN_START_PPM) / STAND_IN_PPM_PER_ACH
    return json.dumps({"ach_rate": svb.snap(min(VENT_MAX, max(VENT_MIN, rate)))})


def lmstudio(model: str) -> Ask:
    """Ask a model served by LM Studio for LLM-Step's structured reply, at temperature 0.

    Needs the llm install group.
    """
    try:
        from openai import APIError

        from simventurebench.llm.providers import (
            build_openai_compatible_client,
            json_schema_response_format,
            require_server,
            resolve_model_id,
        )
        from simventurebench.llm.schemas import ControlOutput
    except ImportError as missing:
        raise SystemExit(f"--lmstudio needs the llm install group, pip install \"simventurebench[llm]\" "
                         f"({missing})") from None

    reply_format = json_schema_response_format(ControlOutput)
    require_server("lmstudio")
    client = build_openai_compatible_client("lmstudio")
    model_id = resolve_model_id("lmstudio", model)

    def ask(system: str, message: str) -> str:
        try:
            reply = client.chat.completions.create(
                model=model_id, temperature=0.0, response_format=reply_format,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": message}])
        except APIError:  # timeout, refused connection, server error: the caller counts a failure
            return ""
        return reply.choices[0].message.content or ""

    return ask


def parse_rate(reply: str) -> float | None:
    """The reply's ``ach_rate`` as a level of the actuator, or None if it holds no rate in 0-4."""
    try:
        rate = float(json.loads(reply)["ach_rate"])
    except (ValueError, KeyError, TypeError):  # not JSON, no ach_rate, or not a number
        return None
    return svb.snap(rate) if VENT_MIN <= rate <= VENT_MAX else None


class LLMController:
    """Asks the model for the rate at every control step, with LLM-Step's prompt.

    Args:
        room: The room.
        ask: Sends the system prompt and one message, returns the reply.
    """

    def __init__(self, room: svb.RoomInfo, ask: Ask) -> None:
        self.ask = ask
        self.system = control_system_prompt(room.target_ppm)
        self.calls = 0
        self.failures = 0
        self.reset()

    def reset(self) -> None:
        """Each morning: no memory of the day before."""
        self.rate = 0.0
        self.readings: deque[float] = deque(maxlen=TREND_READINGS)

    def act(self, obs: svb.Observation) -> float:
        """Ask for the rate of the next 10 min; keep the current one if the reply has none."""
        fields = {"co2": obs.co2_ppm, "time_label": time_label(obs.minute), "current_ach": self.rate}
        if len(self.readings) == TREND_READINGS:
            trend = (obs.co2_ppm - self.readings[0]) / (TREND_READINGS * obs.interval_min)
            message = PHASE2_USER_TEMPLATE_WITH_TREND.format(trend=trend, **fields)
        else:
            message = PHASE2_USER_TEMPLATE_NO_TREND.format(**fields)
        self.readings.append(obs.co2_ppm)
        self.calls += 1
        rate = parse_rate(self.ask(self.system, message))
        if rate is None:
            self.failures += 1
        else:
            self.rate = rate
        return self.rate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--days", type=int, default=2, help="protocol days to run (default 2 of 100)")
    parser.add_argument("--lmstudio", metavar="MODEL", help="ask this model on LM Studio, not the stand-in")
    args = parser.parse_args()
    ask = lmstudio(args.lmstudio) if args.lmstudio else stand_in
    controllers: list[LLMController] = []

    def build(room: svb.RoomInfo) -> LLMController:
        controllers.append(LLMController(room, ask))
        return controllers[-1]

    start = time.perf_counter()
    result = svb.run(build, svb.Scenario(days=args.days), name="my_llm")
    elapsed = time.perf_counter() - start
    calls = sum(controller.calls for controller in controllers)
    failures = sum(controller.failures for controller in controllers)
    print(f"{calls} calls, {failures} without a rate, {elapsed:.1f} s in all")
    print(svb.compare(result)[SHOWN].round(3).to_string())


if __name__ == "__main__":
    main()
