"""The main table's paired test: the gap to PID-Derived in the meeting rooms, and Holm.

Kept apart from :mod:`simventurebench.analysis.figures`, which loads matplotlib, so that
``svb.compare`` applies the same test with the core install.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from simventurebench.protocol.config import MEETING_ROOMS

#: The arm every other arm is tested against.
BASELINE = "pid_derived"
#: The rooms the test runs over: the meeting rooms, where nearly all time above the limit occurs.
TEST_ROOMS = MEETING_ROOMS
#: The tested KPI: share of working time above the scoring limit [%].
PCT = "pct_time_above_limit"


def paired_gap(daily: pd.DataFrame, arm: str, baseline: str = BASELINE) -> tuple[float, float]:
    """Mean paired gap to the baseline on the test rooms, and its Wilcoxon p.

    Args:
        daily: One row per run, room and day, with columns ``run``, ``room``, ``day`` and :data:`PCT`.
        arm: The run to test.
        baseline: The run it is tested against.
    """
    rooms = daily[daily.room.isin(TEST_ROOMS)]
    series = lambda run: rooms[rooms.run == run].set_index(["room", "day"])[PCT].sort_index()  # noqa: E731
    # Rounded before the test: float noise splits genuine ties.
    delta = (series(arm) - series(baseline)).round(9)
    return delta.mean(), (wilcoxon(delta).pvalue if (delta != 0).any() else 1.0)


def holm(pvals: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the input order."""
    adjusted, running = [0.0] * len(pvals), 0.0
    for rank, idx in enumerate(np.argsort(pvals)):
        running = max(running, (len(pvals) - rank) * pvals[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted
