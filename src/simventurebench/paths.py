"""Where SimVentureBench reads its inputs and writes its results.

Every location derives from one project directory, ``SVB_HOME``, which defaults to
the current working directory. Run the commands from the repository root and nothing
needs configuring. Worker processes started with ``spawn`` (the PID gain grid) inherit
the working directory and the environment, so they resolve the same locations as
their parent.

``SVB_RESULTS`` and ``SVB_OUTPUTS`` move the two trees elsewhere, e.g. onto a larger
disk; a relative value is taken under ``SVB_HOME``.
"""

from __future__ import annotations

import os
from pathlib import Path

#: Project directory holding ``results/``, ``outputs/``, ``validation_data/`` and ``.env``.
ROOT: Path = Path(os.environ.get("SVB_HOME", Path.cwd())).resolve()

#: Run folders and the tables derived from them. The data deposit unpacks here and
#: re-runs write here (the LLM runners refuse to overwrite a saved run).
RESULTS: Path = ROOT / os.environ.get("SVB_RESULTS", "results")

#: Generated paper artefacts.
OUTPUTS: Path = ROOT / os.environ.get("SVB_OUTPUTS", "outputs")
#: Figures and the LaTeX tables of the main text.
FIGURES: Path = OUTPUTS / "figures"
#: Table bodies and verbatim listings of the Supplementary Material.
SUPPLEMENT: Path = OUTPUTS / "supplement"
#: Printed reports of the analyses that write no table of their own.
REPORTS: Path = OUTPUTS / "reports"

#: One row per run, appended by every runner.
TRACKER: Path = RESULTS / "experiment_tracker.csv"
#: Per-room occupancy of 500 simulated days, the source of the MPC forecast.
OCCUPANCY_CSV: Path = RESULTS / "occupancy.csv"
#: Third-party datasets of the plant validation (``simventurebench fetch-data --validation``).
VALIDATION_DATA: Path = ROOT / "validation_data"
#: API keys for the hosted models; see ``.env.example``.
ENV_FILE: Path = ROOT / ".env"

#: The simulated office floor: rooms, occupants and their events. Ships with the code.
BUILDING_CONFIG: Path = Path(__file__).resolve().parent / "sim" / "archabm" / "config_min_RL.json"
#: Data the baselines ship with: MPC-Forecast's occupancy profiles, PID-PerRoom's gains and
#: the RL-PPO policies. Also in the data deposit; see NOTICE.
PACKAGE_DATA: Path = Path(__file__).resolve().parent / "data"
