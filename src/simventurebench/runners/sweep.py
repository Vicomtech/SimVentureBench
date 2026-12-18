"""Process-parallel parameter sweeps for the CPU-only batches.

The sensitivity, sensor-noise and operating-target sweeps are all the same shape: run
one simulation per point of a small grid, then score the grid. The points are
independent, so they are embarrassingly parallel -- the PID gain grid's 70 configs took
17 minutes serially on a 10-core machine while pinning exactly one core.

**This is deliberately not** :mod:`simventurebench.llm.parallel`. That module fans out *LLM
calls* with threads, and its worker count is a property of the serving backend
(4 for LM Studio, 1 for anything hosted and reportable, because server-side
continuous batching makes a hosted result depend on which other requests share
its batch). Neither half transfers here:

* Threads buy nothing. Stepping archABM is CPU-bound Python, so the GIL
  serialises exactly the work we want to spread. This uses processes.
* The reproducibility question is the opposite one, and it has a clean answer.
  :func:`simventurebench.protocol.seeds.seed_day` seeds Python's **global** :mod:`random` stream, and
  a process has its own. Each worker builds its own simulator, seeds its own
  stream per day, and shares nothing with its siblings, so a config's output
  cannot depend on what else is running. That is a claim about our code, not a
  hope about someone's server -- and it was checked rather than asserted: in
  development the parallel PID gain grid was byte-identical to the serial run.

Results are returned **in input order**, never completion order, so a caller's
downstream tables cannot depend on scheduling. Same discipline as
``map_rooms``, which applies its results in ``ROOMS`` order on the main thread.

⚠️ **The worker count is measured, not projected.** An estimate projected a 3.6x speedup
for LLM-Rules and measured 2.14x. The figures next to :data:`_RESERVED_CORES` and
:data:`APPROX_RSS_MB_PER_WORKER` are measurements on one machine; re-measure on different
hardware rather than assuming they carry over.

Usage::

    from simventurebench.runners.sweep import map_configs

    def run_one(cfg):            # must be importable: spawn re-imports it
        ...
        return result

    results = map_configs(run_one, configs, max_workers=8)
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Callable, Sequence, TypeVar

from tqdm import tqdm

C = TypeVar("C")
T = TypeVar("T")

#: Leave two cores for the OS and the interactive session. A sweep that saturates
#: every core makes the machine unusable for the hour it runs, and the last two
#: workers buy the least -- memory bandwidth, not core count, is what runs out.
#:
#: Measured on a 10-core development machine (the PID gain grid, 100 d x 14 rooms).
_RESERVED_CORES = 2

#: Per-config peak RSS is ~170 MB (the ExperimentLogger holds 100 days x 14 rooms
#: of CO2, actions and occupancy as DataFrames until it saves). At 8 workers that
#: is ~1.4 GB resident. Raise the worker count on a bigger grid only after
#: checking this still fits, or workers will start swapping and the speedup
#: inverts.
APPROX_RSS_MB_PER_WORKER = 170


def default_max_workers() -> int:
    """Worker count to use when a caller does not specify one.

    Returns:
        ``cpu_count - 2``, floored at 1.
    """
    return max(1, (os.cpu_count() or 1) - _RESERVED_CORES)


def map_configs(
    fn: Callable[[C], T],
    configs: Sequence[C],
    max_workers: int | None = None,
    desc: str = "configs",
    unit: str = "cfg",
) -> list[T]:
    """Run ``fn`` over ``configs``, in parallel processes, returning input order.

    ``max_workers=1`` runs everything in this process with no pool at all, so the
    serial path stays exactly the code it was before parallelism existed -- that
    is what the byte-identity comparison is made against, and what to fall back
    to when debugging a worker crash.

    Args:
        fn: Called with one element of ``configs``. Must be a module-level
            function and its argument and return value must be picklable: the
            start method is ``spawn`` on macOS, so workers re-import the module
            rather than inheriting memory. A lambda or a closure will fail here.
        configs: The grid. Consumed eagerly so length is known for the progress
            bar and for ordering.
        max_workers: Parallel processes; None uses :func:`default_max_workers`.
        desc: Progress-bar label.
        unit: Progress-bar unit.

    Returns:
        One result per config, **in the order of** ``configs``.

    Raises:
        Whatever ``fn`` raises. The first failure propagates and the pool is torn
        down; a sweep with a broken config should stop rather than silently
        return a short grid.
    """
    configs = list(configs)
    workers = max_workers if max_workers is not None else default_max_workers()
    workers = max(1, min(workers, len(configs) or 1))

    if workers == 1:
        return [fn(c) for c in tqdm(configs, desc=desc, unit=unit)]

    results: list[T | None] = [None] * len(configs)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, c): i for i, c in enumerate(configs)}
        for future in tqdm(as_completed(futures), total=len(futures),
                           desc=f"{desc} ({workers}w)", unit=unit):
            results[futures[future]] = future.result()
    return results  # type: ignore[return-value]
