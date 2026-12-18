"""Reading a saved run folder back: the paper's file layout, without the plotting libraries.

Kept apart from :mod:`simventurebench.analysis.plot_utils`, which imports matplotlib and seaborn,
so that the runners and ``compare`` need only the core install.
"""

from pathlib import Path

import pandas as pd


def load_run(output_dir, prefix="", rooms=None):
    """Load co2, actions, and people CSVs from a simulation output directory.

    Args:
        output_dir: Directory containing the CSV files.
        prefix:     Filename prefix (e.g. ``"pid_"``).
        rooms:      Optional list of room IDs to retain.  If None, all rooms
                    are loaded.  Use this to align runs that cover different
                    room sets (e.g. RL was run on 14 rooms; pass
                    ``rooms=[1, 6, 9, 14]`` to keep only the shared rooms).
    """
    path = Path(output_dir)
    co2     = pd.read_csv(path / f"{prefix}co2.csv",     index_col=[0, 1], header=0)
    actions = pd.read_csv(path / f"{prefix}actions.csv", index_col=[0, 1], header=0)
    people  = pd.read_csv(path / f"{prefix}people.csv",  index_col=[0, 1], header=0)
    for df in (co2, actions, people):
        df.columns = df.columns.astype(int)
    if rooms is not None:
        mask = co2.index.get_level_values("room").isin(rooms)
        co2     = co2.loc[mask]
        actions = actions.loc[mask]
        people  = people.loc[mask]
    return co2, actions, people
