"""SimVentureBench: score CO2-based ventilation controllers on a simulated office, paired day by day.

    import simventurebench as svb

    result = svb.run(MyController, svb.Scenario(days=100))
    print(svb.compare(result, ["Linear-DCV"]))

See :mod:`simventurebench.interface` for what a controller sees and returns.
"""
from simventurebench.benchmark import Result, load, run
from simventurebench.comparison import compare
from simventurebench.interface import INFORMATION_LEVELS, DayRecord, Observation, snap
from simventurebench.scenario import RoomInfo, Scenario

__all__ = ["INFORMATION_LEVELS", "DayRecord", "Observation", "Result", "RoomInfo", "Scenario",
           "compare", "load", "run", "snap"]


def __getattr__(name: str) -> object:
    """``svb.TrainingEnv``, imported on first use: it needs gymnasium (the ``rl`` install group)."""
    if name == "TrainingEnv":
        from simventurebench.controllers.rl_env import TrainingEnv

        return TrainingEnv
    raise AttributeError(f"module 'simventurebench' has no attribute {name!r}")
