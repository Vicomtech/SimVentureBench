"""Shared occupancy profile loaders for MPC and LLM controllers."""
from __future__ import annotations

from simventurebench import paths
from pathlib import Path

import numpy as np

_DEFAULT_OCC_CSV = paths.OCCUPANCY_CSV


def load_occupancy_profiles(
    path: str | Path | None = None,
) -> dict[int, np.ndarray]:
    """Load per-room median occupancy profiles from occupancy.csv."""
    import pandas as pd

    csv_path = Path(path) if path else _DEFAULT_OCC_CSV
    df = pd.read_csv(csv_path)
    return {
        int(room_id): (
            df[df["room"] == room_id]
            .drop(columns=["room", "day"])
            .median(axis=0)
            .values
            .astype(float)
        )
        for room_id in sorted(df["room"].unique())
    }


def load_occupancy_profile(
    room_id: int,
    path: str | Path | None = None,
) -> np.ndarray:
    """Load the median per-minute occupancy profile for a single room."""
    profiles = load_occupancy_profiles(path=path)
    if room_id not in profiles:
        raise KeyError(f"Room {room_id} not found in occupancy profiles.")
    return profiles[room_id]
