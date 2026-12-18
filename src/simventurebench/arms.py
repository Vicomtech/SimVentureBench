"""The arms of the benchmark: one registry for names, styles, runs of record and order.

Tables, figures and analyses look an arm up here, so a name, a colour or a run of record
changes in one place. How an arm *runs* stays with its runner: the classical arms, RL and the
reference are built in :mod:`simventurebench.runners.classical` (``ARMS``), each LLM arm
has its own runner (see ``RUNNER`` below).

The module imports nothing from the package, so any module of it can import the registry
without an import cycle.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Style:
    """How every figure draws an arm, so that one arm looks the same in all of them.

    The colours were checked for colour-vision deficiency (OKLab distance x100, CVD
    simulated after Machado et al. 2009): every group of arms that shares a line panel
    (Figs. 2 and 6 of the paper) stays at least 8 apart under protanopia and deuteranopia
    and 15 apart in normal vision, and every colour lies in OKLCH L 0.43-0.78 with
    C >= 0.10. Arms that meet only in the labelled scatter (Fig. 3) also carry labels.

    Attributes:
        colour: Hex colour of the arm's marks.
        marker: Matplotlib marker, one shape per family.
        linestyle: Matplotlib line style, distinct within every line panel.
        filled: False draws the marker hollow (PID-PerRoom, which shares PID-Derived's colour).
    """

    colour: str
    marker: str
    linestyle: str = "-"
    filled: bool = True


#: The four rule-based arms share one colour: they meet only in the labelled scatter.
RULE_BASED = Style("#7cb4fc", "o")
PID_BLUE = "#2981fb"


@dataclass(frozen=True)
class Arm:
    """One arm of the benchmark.

    Attributes:
        key: Code name; the ``run`` column of ``results/main_table_daily.csv``.
        label: As the paper prints it.
        family: ``"classical"``, ``"rl"``, ``"llm"`` or ``"reference"``.
        style: How the figures draw it.
        folder: Run of record under ``results/``; None for an arm pooled from
            replicates (``replicates``) or derived from other runs (PID-PerRoom).
        prefix: Prefix of the run's CSV files (``<prefix>_co2.csv`` ...).
        replicates: Run folders pooled into the arm, one row per room-day (their mean).
    """

    key: str
    label: str
    family: str
    style: Style
    folder: str | None = None
    prefix: str | None = None
    replicates: tuple[str, ...] = ()


def _classical(key: str, label: str, style: Style, family: str = "classical") -> Arm:
    return Arm(key, label, family, style, f"{key}", key)


#: Every arm, in the row order of the Supplementary Material's tables.
ARMS: dict[str, Arm] = {arm.key: arm for arm in (
    _classical("fixed_rate", "Fixed-Rate", RULE_BASED),
    _classical("p_only", "P-Only", RULE_BASED),
    _classical("linear_dcv", "Linear-DCV", RULE_BASED),
    _classical("vent_reset", "Vent-Reset", RULE_BASED),
    _classical("pid_derived", "PID-Derived", Style(PID_BLUE, "o")),
    Arm("pid_per_room", "PID-PerRoom", "classical", Style(PID_BLUE, "o", "--", filled=False)),
    _classical("mpc_forecast", "MPC-Forecast", Style("#17a478", "p", "--")),
    Arm("rl_ppo", "RL-PPO", "rl", Style("#4f30b9", "^", "-."), prefix="rl_ppo",
        replicates=tuple(f"rl_ppo_policy{n}" for n in range(1, 11))),
    Arm("llm_step", "LLM-Step", "llm", Style("#952204", "s", ":"),
        "llm_step", "llm_step"),
    Arm("llm_lessons", "LLM-Lessons", "llm", Style("#d5b317", "s", "--"), "llm_lessons", "llm_lessons"),
    Arm("llm_tuner", "LLM-Tuner", "llm", Style("#f47230", "s", "--"), "llm_tuner",
        "llm_tuner"),
    Arm("llm_rules", "LLM-Rules", "llm", Style("#b42486", "s", "-."), "llm_rules", "llm_rules"),
    _classical("occupancy_aware", "Occupancy-Aware", Style("#0b0b0b", "D"), family="reference"),
)}

#: Runner module of each LLM arm (the classical arms, RL and the reference all run in
#: ``simventurebench.runners.classical``).
RUNNER: dict[str, str] = {
    "llm_step": "simventurebench.runners.llm_step",
    "llm_lessons": "simventurebench.runners.llm_lessons",
    "llm_tuner": "simventurebench.runners.llm_tuner",
    "llm_rules": "simventurebench.runners.llm_rules",
}

#: Library class of each arm in :mod:`simventurebench.baselines`, for ``svb.run``. The LLM
#: arms have runners only.
LIBRARY_CLASS: dict[str, str] = {
    "fixed_rate": "FixedRate", "p_only": "POnly", "linear_dcv": "LinearDCV", "vent_reset": "VentReset",
    "pid_derived": "PIDDerived", "pid_per_room": "PIDPerRoom", "mpc_forecast": "MPCForecast",
    "rl_ppo": "RLPPO", "occupancy_aware": "OccupancyAware",
}

#: Rows of the Supplementary Material's per-arm tables (PID-PerRoom, a selection over the
#: PID gain grid, is added where it applies).
SUPPLEMENT_ORDER: tuple[str, ...] = (
    "fixed_rate", "p_only", "linear_dcv", "vent_reset", "pid_derived", "mpc_forecast", "rl_ppo",
    "llm_step", "llm_lessons", "llm_tuner", "llm_rules", "occupancy_aware")
#: Rows of the main-text tables and of Figs. 4 and 5: from no feedback to the language-model
#: arms, the reference last.
MAIN_TEXT_ORDER: tuple[str, ...] = (
    "fixed_rate", "p_only", "linear_dcv", "vent_reset", "pid_derived", "pid_per_room", "mpc_forecast", "rl_ppo",
    "llm_step", "llm_lessons", "llm_tuner", "llm_rules", "occupancy_aware")

#: Labels of variants that appear in supplementary tables beside the arms.
VARIANT_LABELS: dict[str, str] = {
    "mpc_forecast_realised_occupancy": "MPC-Forecast, realised occupancy",
    "llm_lessons_trained": "LLM-Lessons, trained",
}


@dataclass(frozen=True)
class Cell:
    """One variant of the nightly-reflection test (Fig. S3 of the Supplementary Material)."""

    key: str
    label: str
    table_label: str


#: The five variants of the nightly reflection that the runner offers. The paper reports three
#: (REPORTED_CELLS), and the release holds runs of those three only.
ABLATION_CELLS: dict[str, Cell] = {cell.key: cell for cell in (
    Cell("rules_write", "Rules write the lessons", "rules detect, rules write"),
    Cell("full_findings", "Full findings", "full findings, as in LLM-Lessons"),
    Cell("llm_detects", "LLM detects", "LLM detects, LLM writes"),
    Cell("verdict_only", "Verdict only", "verdict only, no direction"),
    Cell("nobody_detects", "Nobody detects", "nobody detects"),
)}
#: The three the paper reports, from the most the reflector is told to the least.
REPORTED_CELLS: tuple[str, ...] = ("full_findings", "verdict_only", "nobody_detects")
