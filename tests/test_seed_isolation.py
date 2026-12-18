"""Tests that LLM calls cannot shift the seeded occupancy.

The simulator draws its seeded occupancy from Python's global ``random``; the
OpenAI client draws its retry jitter from the same generator. One retried call
used to unpair a whole simulated day while reporting success (2026-09-24).
These tests pin the guard at the choke point, and
the real mechanism: a client retrying against a closed port.

Run from the repo root::

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import contextlib
import io
import random
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


import simventurebench.runners.classical as runner  # noqa: E402
from install_groups import needs  # noqa: E402
from simventurebench.protocol.seeds import isolate_global_rng  # noqa: E402

ROOMS = [1, 6, 9, 14]
SEED = 12345


def draw(room: int) -> int:
    """Stands in for an LLM call that consumes the global RNG (a retry's jitter)."""
    random.random()
    return room


def closed_port() -> int:
    """A localhost port with nothing listening, so every request fails and retries."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def failing_request() -> None:
    """One chat request the OpenAI client retries twice before giving up."""
    import openai

    client = openai.OpenAI(base_url=f"http://127.0.0.1:{closed_port()}/v1", api_key="unused",
                           max_retries=2, timeout=2)
    try:
        client.chat.completions.create(model="m", messages=[{"role": "user", "content": "x"}])
    except openai.APIConnectionError:
        pass


class TestIsolateGlobalRng(unittest.TestCase):

    def test_restores_state_after_draws(self):
        random.seed(SEED)
        before = random.getstate()
        with isolate_global_rng():
            random.random()
        self.assertEqual(random.getstate(), before)

    def test_restores_state_when_the_block_raises(self):
        random.seed(SEED)
        before = random.getstate()
        with self.assertRaises(RuntimeError), isolate_global_rng():
            random.random()
            raise RuntimeError("call failed")
        self.assertEqual(random.getstate(), before)


@needs("llm")
class TestMapRoomsIsGuarded(unittest.TestCase):

    def test_serial_and_concurrent_batches_leave_the_rng_alone(self):
        for workers in (1, 4):
            with self.subTest(workers=workers):
                random.seed(SEED)
                before = random.getstate()
                from simventurebench.llm.parallel import map_rooms

                result = map_rooms(draw, ROOMS, max_workers=workers)
                self.assertEqual(random.getstate(), before)
                self.assertEqual(list(result), ROOMS)


@needs("llm")
class TestTheRealMechanism(unittest.TestCase):
    """The OpenAI client's retry jitter, against a port that refuses connections."""

    def test_an_unguarded_retry_moves_the_rng(self):
        # The hazard itself -- if this ever fails, the client stopped drawing from the
        # global RNG and the guard is belt-and-braces rather than load-bearing.
        random.seed(SEED)
        before = random.getstate()
        failing_request()
        self.assertNotEqual(random.getstate(), before)

    def test_a_guarded_retry_does_not(self):
        random.seed(SEED)
        before = random.getstate()
        with isolate_global_rng():
            failing_request()
        self.assertEqual(random.getstate(), before)


class DrawingPID:
    """PID-Derived that also draws from the global RNG when built, reset and called.

    Stands in for a user's controller with exploration noise, or one whose client
    library draws retry jitter from ``random``.
    """

    def __init__(self, inner) -> None:
        random.random()
        self.inner = inner

    def reset(self, *args) -> None:
        random.random()
        self.inner.reset(*args)

    def __call__(self, co2: float, **kwargs) -> float:
        random.random()
        return self.inner(co2, **kwargs)


class TestClassicalRunnerIsGuarded(unittest.TestCase):
    """A registered controller that draws from the global RNG still gets PID-Derived's days."""

    N_DAYS = 2  # the second day also covers the reset after the next day is seeded

    def run_arm(self, arm: str, folder: str) -> dict[str, bytes]:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            runner.run_experiment(arm, n_days=self.N_DAYS, output_dir=folder, tracker_path=None)
        tag = runner.ARMS[arm].tag
        return {name: (Path(folder) / f"{tag}_{name}.csv").read_bytes() for name in ("people", "co2", "actions")}

    def test_a_drawing_controller_leaves_the_run_equal_to_pid_derived(self):
        drawing = runner.ArmSpec(lambda r, s, t: DrawingPID(runner.ARMS["pid_derived"].build(r, s, t)),
                                 tag="drawing_pid", subdir="drawing_pid")
        with tempfile.TemporaryDirectory() as reference, tempfile.TemporaryDirectory() as drawn, \
                mock.patch.dict(runner.ARMS, {"drawing_pid": drawing}):
            expected = self.run_arm("pid_derived", reference)
            got = self.run_arm("drawing_pid", drawn)
        for name in expected:
            with self.subTest(file=name):
                self.assertEqual(got[name], expected[name])


if __name__ == "__main__":
    unittest.main()
