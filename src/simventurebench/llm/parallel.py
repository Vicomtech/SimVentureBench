"""Concurrent per-room LLM calls, with the reproducibility guard built in.

The four study rooms are independent within a control timestep: each owns its
own controller instance, its own Agno agent and its own HTTP client, reads only
its own CO2 and writes only its own action. Their LLM calls can therefore be
issued concurrently. The same holds for the nightly per-room reflection, which
is the larger win -- reflection calls cost ~9 s against ~1 s for a control call.

🔴 **Why the worker count is provider-dependent, and not for speed.**
Measured 2026-08-23, 24-32 identical logged states at ``temperature = 0``:

===========  ==================  =================================
provider     speedup             output vs the serial run
===========  ==================  =================================
LM Studio    2.28x @ 4 workers   bit-identical, 32/32, every level
OpenRouter   9.95x @ 16 workers  only 20-22/24 decisions reproduce
===========  ==================  =================================

Called *serially*, both providers reproduce perfectly. Only the hosted endpoint
loses determinism under concurrency: server-side continuous batching makes a
result depend on which other requests happen to share its batch, which the
client neither controls nor observes. A number that goes in a table has to be
re-runnable, so hosted runs are serial unless a caller explicitly opts out.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Iterable, TypeVar

from simventurebench.llm.providers import LOCAL_PROVIDERS
from simventurebench.protocol.seeds import isolate_global_rng

T = TypeVar("T")

#: Concurrent requests to a local server. 4 is the measured ceiling: beyond it
#: throughput FALLS (8/12/16 workers all scored below 4), because decode is
#: memory-bandwidth bound and LM Studio caps concurrent slots at PARALLEL=4.
#: It also happens to match the four study rooms exactly.
LOCAL_MAX_WORKERS = 4


def default_workers(provider: str, *, reportable: bool = True) -> int:
    """Worker count for this provider.

    Args:
        provider: One of :data:`simventurebench.llm.providers.PROVIDERS`.
        reportable: True when the run's numbers will be reported. Hosted runs are
            then forced serial, because concurrent hosted calls are not
            reproducible. Pass False only for throwaway work -- smoke tests,
            capability probes -- where the exact decisions never enter a table.

    Returns:
        The number of concurrent requests to issue.
    """
    if provider in LOCAL_PROVIDERS:
        return LOCAL_MAX_WORKERS
    return 1 if reportable else 8


def resolve_workers(provider: str, configured: int | None, *,
                    reportable: bool = True) -> int:
    """Apply a config override on top of :func:`default_workers`.

    Args:
        provider: One of :data:`simventurebench.llm.providers.PROVIDERS`.
        configured: An explicit worker count, or None to derive from the provider.
        reportable: See :func:`default_workers`.

    Returns:
        The worker count to use, at least 1.
    """
    if configured is None:
        return default_workers(provider, reportable=reportable)
    return max(1, int(configured))


def map_rooms(fn: Callable[[int], T], rooms: Iterable[int],
              max_workers: int = 1) -> dict[int, T | BaseException]:
    """Apply ``fn`` to each room, concurrently, preserving room order.

    Exceptions are captured per room rather than raised, so one room's failed
    LLM call cannot discard the other three rooms' completed work -- the caller
    decides what a failure means (the runners mark the step not-ok and continue).

    Args:
        fn: Called with one room id. Must touch only that room's state.
        rooms: Room ids, in the order the result should be keyed.
        max_workers: Concurrent calls. 1 runs strictly serially in-thread, with
            no executor created at all, so the serial path stays byte-identical
            to the pre-parallel code.

    Returns:
        ``{room: result_or_exception}``, insertion-ordered to match ``rooms``.

    The global ``random`` state is restored afterwards (:func:`isolate_global_rng`):
    the LLM stack can draw from it, and the simulator's seeded occupancy draws from
    the same generator.
    """
    with isolate_global_rng():
        return _map_rooms(fn, list(rooms), max_workers)


def _map_rooms(fn: Callable[[int], T], rooms: list[int],
               max_workers: int) -> dict[int, T | BaseException]:
    """:func:`map_rooms` without the RNG guard."""
    out: dict[int, T | BaseException] = {}

    if max_workers <= 1 or len(rooms) <= 1:
        for r in rooms:
            try:
                out[r] = fn(r)
            except BaseException as exc:  # noqa: BLE001 -- surfaced to the caller
                out[r] = exc
        return out

    with ThreadPoolExecutor(max_workers=min(max_workers, len(rooms))) as ex:
        futures = {r: ex.submit(fn, r) for r in rooms}
        # Iterate `rooms`, not as-completed: the result dict -- and therefore the
        # order every caller logs in -- must not depend on which call finished
        # first, or the logs stop being byte-comparable between runs.
        for r in rooms:
            try:
                out[r] = futures[r].result()
            except BaseException as exc:  # noqa: BLE001
                out[r] = exc
    return out


def raise_first(results: dict[int, Any]) -> None:
    """Re-raise the first captured exception, if any, in room order.

    Args:
        results: The mapping returned by :func:`map_rooms`.

    Raises:
        BaseException: The first exception encountered, in room order.
    """
    for room, value in results.items():
        if isinstance(value, BaseException):
            raise value
