"""The simulated office floor: its 14 rooms, read from the building file.

The floor comes from ArchABM (Martínez et al. 2022, Building and Environment 207, 108495,
https://doi.org/10.1016/j.buildenv.2021.108495), where all of its rooms were simulated.
Its 60 occupants move through all 14 rooms (desks, meetings, coffee, restrooms, lunch),
so the head count in any one room comes from where people are in the whole building, and
every room is simulated. The benchmark controls and scores only four of them,
:data:`simventurebench.protocol.config.ROOMS`. The other ten are simulated but neither
controlled nor scored. Rooms share no air, so the other ten do not change the four rooms'
CO2.

:data:`ROOM_DESIGN` is the repo's one room table. It is read from the building file the
simulator loads (:data:`simventurebench.protocol.config.CONFIG`, by default
``sim/archabm/config_min_RL.json``), so a change to that file changes it everywhere.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from simventurebench import paths
from simventurebench.protocol.config import CONFIG


@dataclass(frozen=True)
class RoomDesign:
    """Design parameters of one room, as the building file gives them."""

    name: str
    area_m2: float
    height_m: float
    design_occupancy: int

    @property
    def volume_m3(self) -> float:
        """Room volume [m³]."""
        return self.area_m2 * self.height_m


def _load_rooms(path: Path) -> dict[int, RoomDesign]:
    """Every room of a building file, keyed by its ArchABM place ID (its position in ``places``).

    Places without an area are not rooms: ``home``, and ``time``, the pseudo-place of the
    agent that serves as ArchABM's clock.
    """
    places = json.loads(path.read_text())["places"]
    return {place_id: RoomDesign(p["name"], p["area"], p["height"], p["capacity"])
            for place_id, p in enumerate(places) if p["area"] is not None}


ROOM_DESIGN: dict[int, RoomDesign] = _load_rooms(Path(CONFIG or paths.BUILDING_CONFIG))
