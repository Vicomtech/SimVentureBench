"""Replay logged controller states through a serving backend.

Earlier scripts each re-implemented this loop, and all made the same mistake: they sent
``PHASE2_SYSTEM_PROMPT`` unformatted, so the model was told its target was the literal
string ``{co2_target:.0f}``. This module writes the loop once, with the guard that makes
the mistake impossible.

Replaying *logged* states is what makes a backend comparison clean: the same
prompts go to both sides, so occupancy, room and time-of-day are held identical by
construction and only the serving stack varies.

Two comparison functions are provided rather than one, because the repo already
used both conventions and they answer different questions -- see
:func:`self_reproducible` and :func:`decision_agreement`.
"""
from __future__ import annotations

from simventurebench import paths
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from simventurebench.llm.prompts import control_system_prompt
from simventurebench.llm.providers import json_schema_response_format
from simventurebench.llm.schemas import ControlOutput
from simventurebench.protocol.ventilation import discretise_ach

#: The 109 logged room-6 states every determinism and equivalence probe replays.
#: Recorded 2026-04-09 at TIMESTEP=5 under prompt v2; the *user* templates have not
#: changed since, so the prompts replay faithfully. Only the system prompt moved,
#: which is supplied fresh by :func:`control_system_prompt`.
DEFAULT_CORPUS = (paths.RESULTS / "serving_latency_corpus/ministral-3_8b/room06_interactions.jsonl")

#: Native structured-output request. LM Studio rejects ``json_object`` mode
#: outright, so this is the only path that works there.
RESPONSE_FORMAT: dict[str, Any] = json_schema_response_format(ControlOutput)


@dataclass(frozen=True)
class ReplayState:
    """One logged controller state to replay."""

    minute: int
    prompt: str
    ach_reference: float | None


@dataclass(frozen=True)
class ReplayResult:
    """Outcome of one replay pass."""

    raw: list[str | None]
    ach: list[float | None]
    ach_raw: list[float | None]
    latencies_s: list[float]
    wall_s: float
    errors: int
    served_model: str | None
    first_error: str | None = None

    @property
    def calls_per_s(self) -> float:
        """Throughput over the whole pass, including any queueing."""
        return len(self.raw) / self.wall_s if self.wall_s else 0.0


def load_corpus(
    path: str | Path = DEFAULT_CORPUS, limit: int | None = None
) -> list[ReplayState]:
    """Load logged controller states from an interactions JSONL file.

    Args:
        path: Interactions JSONL written by :class:`simventurebench.llm.interaction_logger.LLMInteractionLogger`.
        limit: Keep only the first N states. None keeps all.

    Returns:
        The states, in logged order.

    Raises:
        FileNotFoundError: If the corpus does not exist.
    """
    lines = Path(path).read_text().splitlines()
    states = []
    for line in lines:
        row = json.loads(line)
        states.append(
            ReplayState(
                minute=row["minute"],
                prompt=row["prompt"],
                ach_reference=row.get("ach_final"),
            )
        )
    return states[:limit] if limit else states


def _one_call(
    make_client: Callable[[], Any],
    model_id: str,
    system_prompt: str,
    prompt: str,
    max_tokens: int,
    retries: int,
) -> tuple[str | None, float, str | None, str | None]:
    """Issue one call, timing it in-thread.

    Returns:
        ``(content, latency_s, served_model, error)``.
    """
    last_error: str | None = None
    for attempt in range(retries + 1):
        start = time.perf_counter()
        try:
            # A client per call, not one shared across threads. Every concurrent
            # measurement that worked did it this way; sharing one client across
            # 4 workers produced a retry
            # storm -- calls exceeding the client timeout while the server kept
            # working the abandoned request, at 0.18 calls/s against 0.95 serial.
            response = make_client().chat.completions.create(
                model=model_id,
                temperature=0.0,
                max_tokens=max_tokens,
                response_format=RESPONSE_FORMAT,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
            )
            elapsed = time.perf_counter() - start
            content = response.choices[0].message.content
            return (
                content.strip() if content else None,
                elapsed,
                getattr(response, "model", None),
                None if content else "empty content",
            )
        except Exception as exc:  # noqa: BLE001 -- surfaced in ReplayResult.errors
            last_error = f"{type(exc).__name__}: {str(exc)[:120]}"
            if attempt < retries:
                time.sleep(2.0)
    return None, 0.0, None, last_error


def replay(
    make_client: Callable[[], Any],
    model_id: str,
    states: list[ReplayState],
    *,
    workers: int = 1,
    warmup: int = 0,
    system_prompt: str | None = None,
    max_tokens: int = 100,
    retries: int = 2,
) -> ReplayResult:
    """Replay states through one backend and record decisions and timings.

    Per-call latency is measured inside the worker thread and reported separately
    from wall-clock throughput: under concurrency the two answer different
    questions, and the paper's edge-feasibility claim rests on the former
    while the production schedule rests on the latter.

    Args:
        make_client: Zero-argument factory returning a fresh OpenAI-compatible
            client. A factory rather than a client because each worker thread
            must get its own -- see :func:`_one_call`.
        model_id: Provider-specific model id, quantization suffix included.
        states: States to replay, from :func:`load_corpus`.
        workers: Concurrent requests. 1 runs strictly in-thread with no executor.
        warmup: Discard this many leading states before timing, to exclude
            model-load and cache-warming effects.
        system_prompt: Defaults to :func:`control_system_prompt`.
        max_tokens: Per-call output cap.
        retries: Retries per call on exception.

    Returns:
        A :class:`ReplayResult` whose lists are in ``states`` order.

    Raises:
        ValueError: If the system prompt still contains format placeholders.
    """
    prompt_text = system_prompt if system_prompt is not None else control_system_prompt()
    # The one line that would have caught all four probe scripts.
    if "{" in prompt_text:
        raise ValueError(
            "system prompt still contains format placeholders -- "
            "PHASE2_SYSTEM_PROMPT is a TEMPLATE; use control_system_prompt()"
        )

    def call(state: ReplayState) -> tuple[str | None, float, str | None, str | None]:
        return _one_call(make_client, model_id, prompt_text, state.prompt, max_tokens, retries)

    if warmup:
        for state in states[:warmup]:
            call(state)

    start = time.perf_counter()
    if workers <= 1:
        outcomes = [call(s) for s in states]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # ex.map preserves input order, so the result vectors stay comparable
            # between passes regardless of which call finished first.
            outcomes = list(pool.map(call, states))
    wall_s = time.perf_counter() - start

    raw = [o[0] for o in outcomes]
    latencies = [o[1] for o in outcomes if o[0] is not None]
    served = next((o[2] for o in outcomes if o[2]), None)
    errors = [o[3] for o in outcomes if o[3]]

    ach: list[float | None] = []
    ach_raw: list[float | None] = []
    for content in raw:
        try:
            value = float(json.loads(content)["ach_rate"]) if content else None
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            value = None
        ach_raw.append(value)
        ach.append(None if value is None else discretise_ach(value))

    return ReplayResult(
        raw=raw,
        ach=ach,
        ach_raw=ach_raw,
        latencies_s=latencies,
        wall_s=wall_s,
        errors=len(errors),
        served_model=served,
        first_error=errors[0] if errors else None,
    )


def self_reproducible(a: ReplayResult, b: ReplayResult) -> tuple[int, int]:
    """Count identical RAW responses between two passes.

    The strictest comparison: byte-equal JSON. It catches formatting and
    precision drift that :func:`decision_agreement` would hide, which is what you
    want when asking "is this configuration reproducible at all?".

    Args:
        a: First pass.
        b: Second pass.

    Returns:
        ``(matching, total)``.
    """
    return sum(1 for x, y in zip(a.raw, b.raw) if x == y), len(a.raw)


def numeric_agreement(a: ReplayResult, b: ReplayResult) -> tuple[int, int]:
    """Count identical PARSED ``ach_rate`` values between two passes.

    Sits between :func:`self_reproducible` and :func:`decision_agreement`: it
    ignores JSON formatting and the model's prose fields, but not the numeric
    choice the model actually made. A pair that agrees categorically while
    disagreeing here is one the discretiser happened to rescue.

    Args:
        a: First pass.
        b: Second pass.

    Returns:
        ``(matching, total)``.
    """
    return sum(1 for x, y in zip(a.ach_raw, b.ach_raw) if x == y), len(a.ach_raw)


def decision_agreement(a: ReplayResult, b: ReplayResult) -> tuple[int, int]:
    """Count identical DISCRETISED decisions between two passes.

    The discretised ACH is the only thing that reaches the simulator, so ``3.5``
    and ``3.50`` are behaviourally identical. This is the right comparison when
    asking "would adopting this configuration change the experiment's results?".

    Args:
        a: First pass.
        b: Second pass.

    Returns:
        ``(matching, total)``.
    """
    return sum(1 for x, y in zip(a.ach, b.ach) if x == y), len(a.ach)
