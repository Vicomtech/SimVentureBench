"""Base class for LLM-based ventilation controllers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from simventurebench.protocol.ventilation import (
    CO2_OPERATING_TARGET,
    CO2_SCORING_LIMIT,
    VENT_MIN,
    VENT_MAX,
    VENT_STEP,
    discretise_ach,
)

__all__ = [
    "BaseLLMController",
    "CO2_OPERATING_TARGET",
    "CO2_SCORING_LIMIT",
    "VENT_MIN",
    "VENT_MAX",
    "VENT_STEP",
    "discretise_ach",
]


class BaseLLMController(ABC):
    """Base interface for LLM-based ventilation controllers.
    
    Matches the calling convention of PIDController: __call__(co2) -> float.
    All subclasses must implement the actual LLM query logic.
    """

    def __init__(
        self,
        co2_limit: float = CO2_SCORING_LIMIT,
        co2_target: float = CO2_OPERATING_TARGET,
    ) -> None:
        """Initialize the controller.

        Args:
            co2_limit:  Hard CO2 limit [ppm] the run is *scored* against.
            co2_target: Operating target [ppm] the controller is told to *track*.
                Every arm -- PID, MPC, DCV and all LLM placements -- receives the
                same target; scoring stays at the limit. See simventurebench.protocol.ventilation.
        """
        self._current_ach: float = VENT_MIN
        self._co2_limit: float = co2_limit
        self._co2_target: float = co2_target
        self.last_interaction: dict[str, Any] | None = None

    def reset(self) -> None:
        """Reset controller state between days.
        
        Call this at the start of each new simulated day, matching
        the pattern from PIDController.reset().
        """
        self._current_ach = VENT_MIN
        self.last_interaction = None

    @abstractmethod
    def __call__(self, co2: float, **kwargs) -> float:
        """Return mechanical ventilation ACH for the current CO2 level.
        
        Args:
            co2: Current room CO2 concentration [ppm].
            **kwargs: Additional context (for future phases: time_of_day, etc.).
        
        Returns:
            Mechanical ventilation rate [ACH], discretised to VENT_STEP.
        """
        ...
