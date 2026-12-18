"""The paper's figures and generated tables, rebuilt on the current arms and limit.

Everything here reads the per-room-day tables ``simventurebench.analysis.main_table``
writes -- 1215 ppm, binned against the occupancy-aware reference, paired by
construction -- or scores stored runs the same way. Outputs go to ``outputs/figures/``.
Every arm is drawn in its style from :mod:`simventurebench.arms`, so one arm looks the
same in every figure. Magnitudes (heat maps, energy terms) use ColorBrewer's YlGnBu, whose
lightness carries the order; the gain landscape stays grey, so that the arms' markers on it
stand out.

* **Table 1** (``table1_main``) -- every reported arm's KPIs over 4 rooms x 100 days
  (mean, 95 % CI over days), plus its paired gap to PID-Derived in the meeting rooms
  (Wilcoxon, Holm over the 12 comparisons). PID-PerRoom is scored on the 100 days by
  cross-fit, each half with the gains selected on the other half (``analysis.main_table``).
  ``table_main_text`` is its main-text form.
* **Fig. 1** (Fig. 3 of the paper) -- time above the limit against outdoor air in m³ per
  room-day: every arm at its reported setting, PID-Derived's target sweep, the arms not
  dominated at the common target, and every arm on the four further day sets.
* **The energy figure** (``fig_energy_main``) -- where each arm's derived energy goes (``simventurebench.analysis.energy``):
  conditioning (m³ rescaled), the fan's floor had the same air come at a constant rate, and
  the fan's extra from switching.
* **Fig. F** -- the RL arm's training: mean episode reward against environment steps for
  the ten policies of record.
* The day-set table (every arm on the five day sets), the noise table and the rule table.
* The graphical abstract's two insets (``ga_day_trace.csv``): CO2 under PID-Derived, LLM-Step
  and LLM-Rules in the small meeting room on Fig. 2's day; the abstract draws them itself.

Run from the repo root, after ``python -m simventurebench.analysis.main_table``::

    python -m simventurebench.analysis.figures
"""
from __future__ import annotations

from simventurebench import paths
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, PowerNorm
from matplotlib.lines import Line2D
from statsmodels.stats.multitest import multipletests


from simventurebench.analysis.main_table import (
    DEFAULT_OUT as MAIN_TABLE,
    LLM_ARMS,
    N_DAYS,
    RL_ARM,
    RL_REPLICATES,
    RL_TRAINING_SEEDS,
    ORACLE,
    REFERENCE,
    RESULTS,
    REPLICATES_SUFFIX,
    ROOMS,
)
from simventurebench.analysis.energy import load_arms, per_arm, split_all, with_table
from simventurebench.analysis.kpi import ROOM_VOLUMES, _ci95, compute_kpis
from simventurebench.analysis.paired import BASELINE, PCT, paired_gap
from simventurebench.runners.pid_per_room import SIMC, daily_axes
from simventurebench.analysis.runs import load_run
from simventurebench.runners.classical import ARMS as CLASSICAL_ARMS
from simventurebench.runners.pid_simc import simc_grid_key
from simventurebench import arms
from simventurebench.protocol.config import ROOM_NAMES
from simventurebench.protocol.ventilation import CO2_OPERATING_TARGET, CO2_SCORING_LIMIT, WH_END, WH_START

OUT_DIR = paths.FIGURES
REPLICATES_TABLE = MAIN_TABLE.with_name(f"{MAIN_TABLE.stem}{REPLICATES_SUFFIX}{MAIN_TABLE.suffix}")
AIR = "vent_ach_h"
AIR_M3 = "air_vol_m3"

#: Each arm's colour, marker and line style (arms.Style), the same in every figure.
STYLE = {key: arm.style for key, arm in arms.ARMS.items()}
#: The marker shape of each family, for the legends; drawn in neutral ink, as colour names the arm.
FAMILY_SHAPES = (("o", "Rule-based and PID"), ("p", "MPC"), ("^", "RL"), ("s", "Language model"),
                 ("D", "Reference"))
MUTED = "#a3a29c"
INK, INK_SECONDARY, GRID, AXIS_RULE, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#ffffff"
#: Magnitude ramp, light to dark: ColorBrewer's YlGnBu (9 classes). Its lightness falls steadily,
#: so the order survives colour-vision deficiency.
MAGNITUDE_RAMP = ("#ffffd9", "#edf8b1", "#c7e9b4", "#7fcdbb", "#41b6c4", "#1d91c0", "#225ea8", "#253494",
                  "#081d58")
#: Grey ordinal ramp for the gain landscape, whose markers carry the arms' colours. Its lightest
#: step keeps 2:1 against the surface (contrast rule for ordinal ramps).
GREY_ORDINAL = ("#b8b8b8", "#999999", "#7a7a7a", "#5c5c5c", "#3e3e3e", "#222222")

LABELS = {key: arm.label for key, arm in arms.ARMS.items()}
#: Arms in the generated LaTeX, typeset by the paper's \arm macro.
TEX_LABELS = {key: rf"\arm{{{label}}}" for key, label in LABELS.items()}
FAMILY_ORDER = ("classical", "llm", "reference")


def arm_colours_tex() -> str:
    """The reported arms' colours as xcolor definitions (``arm`` + the name without hyphens), for the
    paper's hand-drawn figures, so that they take their colours from this registry too."""
    lines = ["% Written by simventurebench.analysis.figures from simventurebench/arms.py; do not edit."]
    lines += [rf"\definecolor{{arm{arm.label.replace('-', '')}}}{{HTML}}{{{arm.style.colour[1:].upper()}}}"
              for arm in arms.ARMS.values()]
    return "\n".join(lines) + "\n"


def mark(ax: plt.Axes, arm: str, x, y, size: float = 64, **kwargs) -> None:
    """An arm's marker in its style: filled with a surface ring, or hollow in its colour."""
    style = STYLE[arm]
    face, edge = (style.colour, SURFACE) if style.filled else (SURFACE, style.colour)
    ax.scatter(x, y, s=size, marker=style.marker, facecolors=face, edgecolors=edge,
               linewidths=1.4 if style.filled else 1.5, **kwargs)


def arm_handle(arm: str, line: bool = False, **kwargs) -> Line2D:
    """A legend entry in the arm's style: its marker, and its line if the figure draws lines."""
    style = STYLE[arm]
    return Line2D([], [], color=style.colour, linestyle=style.linestyle if line else "", marker=style.marker,
                  markerfacecolor=style.colour if style.filled else SURFACE, markeredgecolor=style.colour,
                  label=LABELS[arm], **kwargs)

#: Each classical arm's one-knob sweep, as result-directory suffixes: flow scale for
#: fixed_rate, operating target for the feedback arms. "" is the reported setting.
TARGET_SWEEP = ("_target915", "", "_target1115", "_target1215")
FRONTS = {
    "fixed_rate": ("_fr0.5", "_fr0.75", "", "_fr1.25", "_fr1.5"),
    "p_only": TARGET_SWEEP, "linear_dcv": TARGET_SWEEP, "vent_reset": TARGET_SWEEP,
    "pid_derived": TARGET_SWEEP, "mpc_forecast": TARGET_SWEEP,
}
#: Sweep points as first published, to 3 decimals: (arm, suffix, %, ACH.h).
FRONT_ANCHORS = (("fixed_rate", "_fr0.5", 41.150, 5.177),
                 ("pid_derived", "_target1215", 12.750, 7.474),
                 ("mpc_forecast", "_target1215", 19.714, 6.768))
ANCHOR_TOLERANCE = 0.0005


# ── Table 1 ──────────────────────────────────────────────────────────────────
TABLE_KPIS = {PCT: "% > limit", "exceedance_ppm_min": "exceedance [ppm·min]", AIR_M3: "air [m³]",
              "energy_kwh": "energy [kWh]", "pct_at_target": "near occ.-aware [%]",
              "actuator_travel_ach": "travel [ACH]"}


def arm_rows(daily: pd.DataFrame) -> pd.DataFrame:
    """Per arm: KPI means over room-days, and the headline's 95 % CI over days."""
    means = daily.groupby("run")[list(TABLE_KPIS)].mean()
    per_day = daily.groupby(["run", "day"])[PCT].mean()
    means["pct_ci95"] = [_ci95(per_day.loc[arm].to_numpy())[1] for arm in means.index]
    means["family"] = daily.groupby("run")["family"].first()
    means["days"] = daily.groupby("run")["day"].agg(lambda d: f"{d.min()}-{d.max()}")
    return means


def table1(main: pd.DataFrame) -> pd.DataFrame:
    """The reported arms over 100 days, PID-PerRoom among them by cross-fit.

    Holm runs over every comparison with the baseline in the table: the other reported arms,
    the reference among them. Outdoor air and energy are also given relative to the baseline.
    """
    table = arm_rows(main)
    gaps = {arm: paired_gap(main, arm) for arm in table.index if arm != BASELINE}
    table["gap_vs_baseline"] = pd.Series({arm: gap for arm, (gap, _) in gaps.items()})
    p_values = pd.Series({arm: p for arm, (_, p) in gaps.items()})
    table["p_holm"] = pd.Series(multipletests(p_values, method="holm")[1], index=p_values.index)
    table["air_vs_baseline_pct"] = (table[AIR_M3] / table.loc[BASELINE, AIR_M3] - 1) * 100
    table["energy_vs_baseline_pct"] = (table.energy_kwh / table.loc[BASELINE, "energy_kwh"] - 1) * 100
    table["order"] = table.family.map(FAMILY_ORDER.index)
    return table.sort_values(["order", PCT]).drop(columns="order")


def signed_tex(value: float, digits: int) -> str:
    """A signed number for LaTeX, with a true minus sign; one that rounds to zero prints without a sign."""
    text = f"{value:+.{digits}f}"
    return f"{0:.{digits}f}" if float(text) == 0 else text.replace("-", "$-$")


def p_tex(p: float) -> str:
    return "$<$0.001" if p < 1e-3 else f"{p:.3f}"


def table1_latex(table: pd.DataFrame) -> str:
    """Table 1 as a LaTeX table in the draft's \\hline style."""
    # Two-line headers keep nine columns inside the elsarticle text width. The second line is
    # braced: "\\[ppm...]" would parse as \\[<length>], a line break with a spacing argument.
    stack = lambda top, bottom: rf"\shortstack{{{top}\\{{{bottom}}}}}"
    head = " & ".join(["Arm", stack(r"\% $>$", "limit"), stack("exc.", r"[ppm$\cdot$min]"),
                       stack("air", r"[m$^3$]"), stack("energy", "[kWh]"),
                       stack("near occ.-aware", r"[\%]"), stack("travel", "[ACH]"),
                       stack(r"$\Delta$ vs PID", "[pts]"), r"$p_\mathrm{Holm}$"])
    lines = [r"\begin{table}[ht]", r"\centering", r"\small", r"\begin{tabular}{lrrrrrrrr}", r"\hline",
             head + r" \\ \hline"]
    for arm, row in table.iterrows():
        name = TEX_LABELS[arm]
        gap = "--" if arm == BASELINE else signed_tex(row.gap_vs_baseline, 2)
        p = "--" if arm == BASELINE else p_tex(row.p_holm)
        cells = [name, f"{row[PCT]:.2f} $\\pm$ {row.pct_ci95:.2f}", f"{row.exceedance_ppm_min:.1f}",
                 f"{row[AIR_M3]:.0f}", f"{row.energy_kwh:.2f}", f"{row.pct_at_target:.1f}",
                 f"{row.actuator_travel_ach:.1f}", gap, p]
        lines.append(" & ".join(cells) + r" \\" + (r" \hline" if arm == table.index[-2] else ""))
    lines += [r"\hline", r"\end{tabular}",
              r"\caption{Main benchmark, rooms 1/6/9/14 over 100 paired seeded days at the "
              r"1215\,ppm limit. \% $>$ limit: share of working time, mean $\pm$ 95\,\% CI over days; "
              r"exceedance, air, energy and actuator travel are means per room-day. $\Delta$: paired "
              r"difference in \% $>$ limit from \arm{PID-Derived} over rooms 6 and 9, Wilcoxon signed-rank, "
              rf"Holm-corrected over the {len(table) - 1} comparisons. \arm{{Occupancy-Aware}}: a one-step "
              r"minimum-air reference that knows the next step's occupancy; not an optimum and not an "
              rf"implementable arm. \arm{{RL-PPO}}: the mean of {len(RL_REPLICATES)} policies from separate "
              r"training runs. \arm{PID-PerRoom}: each half of the days scored with the gains selected "
              r"on the other half.}",
              r"\label{tab:main}", r"\end{table}"]
    return "\n".join(lines) + "\n"


#: Row order of the main-text tables and of Figs. 4 and 5: from no feedback to the language-model
#: arms, the reference last.
MAIN_TEXT_ORDER: tuple[str, ...] = arms.MAIN_TEXT_ORDER


def table_main_text_latex(table: pd.DataFrame) -> str:
    """The main-text results table, the baseline marked; no caption (the paper owns it)."""
    table = table.loc[list(MAIN_TEXT_ORDER)]
    stack = lambda top, bottom: rf"\shortstack{{{top}\\{{{bottom}}}}}"
    head = " & ".join(["Arm", stack("Time above limit,", r"all rooms [\%]"), stack("Outdoor air", r"[m$^3$]"),
                       stack(r"Air against", r"\arm{PID-Derived} [\%]"), stack("Energy", "[kWh]"),
                       stack(r"Energy against", r"\arm{PID-Derived} [\%]"),
                       stack("Near", r"\arm{Occupancy-Aware} [\%]"),
                       stack(r"$\Delta$, meeting", "rooms [points]"), r"$p$"])
    # The space under the top rule keeps it clear of the two-line headers.
    lines = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\hline\noalign{\vskip 2pt}", head + r" \\ \hline"]
    for arm, row in table.iterrows():
        name = TEX_LABELS[arm] + (" (baseline)" if arm == BASELINE else "")
        baseline = arm == BASELINE
        cells = [name, f"{row[PCT]:.2f} $\\pm$ {row.pct_ci95:.2f}", f"{row[AIR_M3]:.0f}",
                 "--" if baseline else signed_tex(row.air_vs_baseline_pct, 1), f"{row.energy_kwh:.1f}",
                 "--" if baseline else signed_tex(row.energy_vs_baseline_pct, 1),
                 f"{row.pct_at_target:.0f}", "--" if baseline else signed_tex(row.gap_vs_baseline, 2),
                 "--" if baseline else p_tex(row.p_holm)]
        lines.append(" & ".join(cells) + r" \\" + (r" \hline" if arm == table.index[-2] else ""))
    return "\n".join(lines + [r"\hline", r"\end{tabular}"]) + "\n"


DAY_SETS = ("v1", "v2", "v3", "v4", "v5")


def table_day_sets_latex(table: pd.DataFrame) -> str:
    """Every arm on the five day sets: time above the limit per set and pooled, and the pooled test.

    ``table`` is :func:`simventurebench.analysis.day_sets.all_arms`. A set an arm did not run
    prints as "--"; its pooled values are over the sets it ran.
    """
    head = [r" & \multicolumn{6}{c}{Time above the limit, all rooms [\%]} & "
            r"\multicolumn{4}{c}{Pooled, against \arm{PID-Derived} on the same days} \\",
            "Arm & " + " & ".join(f"Set {n}" for n in range(1, 6)) + r" & Pooled & Air [\%] & "
            r"Range of sets [\%] & $\Delta$ [points] & $p$ \\ \hline"]
    lines = [r"\begin{tabular}{@{}lrrrrrrrrrr@{}}", r"\hline", *head]
    for arm in MAIN_TEXT_ORDER:
        row = table.loc[arm]
        name = TEX_LABELS[arm] + (" (baseline)" if arm == BASELINE else "")
        cells = [name] + ["--" if np.isnan(row.get(f"pct_{s}", np.nan)) else f"{row[f'pct_{s}']:.2f}"
                          for s in DAY_SETS] + [f"{row.pct_pooled:.2f}"]
        if arm == BASELINE:
            cells += ["--"] * 4
        else:
            spread = "--" if row.sets == 1 else f"{signed_tex(row.air_low, 1)} to {signed_tex(row.air_high, 1)}"
            cells += [signed_tex(row.air_pooled, 1), spread, signed_tex(row.gap_meeting, 2), p_tex(row.p_holm)]
        lines.append(" & ".join(cells) + r" \\" + (r" \hline" if arm == MAIN_TEXT_ORDER[-2] else ""))
    return "\n".join(lines + [r"\hline", r"\end{tabular}"]) + "\n"


#: Arms that read the CO2 sensor and ran the protocol days under noise, in the table's order;
#: ``tuner_rules`` is LLM-Tuner's prompt rules applied by code. Fixed-Rate reads no sensor and
#: Occupancy-Aware the true occupancy; the per-step LLM arms and PID-PerRoom were not run under noise.
NOISE_ROWS = ("p_only", "linear_dcv", "vent_reset", "pid_derived", "mpc_forecast", "rl_ppo", "llm_tuner", "tuner_rules", "llm_rules")
#: Anchors of the noise table, as published (time above the limit [%]).
NOISE_PUBLISHED = {"pid_derived|75": "2.205", "mpc_forecast|105": "0.745", "llm_tuner|25": "1.291",
                   "llm_tuner|105": "9.177", "tuner_rules|25": "4.96", "tuner_rules|105": "8.94"}


def noise_run(arm: str, sigma: int) -> pd.DataFrame:
    """Per room-day scores of one arm at one noise level (0: the run of record)."""
    from simventurebench.analysis.day_sets import RESULTS as RUNS  # lazy: heavy imports
    from simventurebench.analysis.supplement import pooled, score
    from simventurebench.llm.pid_tuner import RULE_VARIANTS
    tag = f"_noise{sigma}" if sigma else ""
    if arm == "rl_ppo":
        return pooled([RUNS / f"rl_ppo{tag}_policy{n}" for n in RL_TRAINING_SEEDS], "rl_ppo")
    if arm == "tuner_rules":  # the three readings of the rules hardly differ: their mean
        return pd.concat([score(RUNS / f"llm_tuner_rules_as_code_{v}{tag}", "llm_tuner") for v in RULE_VARIANTS]
                         ).groupby(["room", "day"]).mean()
    folder, prefix = (arms.ARMS[arm].folder, arms.ARMS[arm].prefix)
    return score(RUNS / f"{folder}{tag}", prefix)


def noise_table() -> pd.DataFrame:
    """Per arm and noise level: time above the limit, and outdoor air against the same arm without noise."""
    from simventurebench.analysis.day_sets import NOISE_LEVELS  # lazy: heavy imports
    rows = []
    for arm in NOISE_ROWS:
        runs = {sigma: noise_run(arm, sigma) for sigma in (0, *NOISE_LEVELS)}
        rows.append({"arm": arm, **{f"pct_{s}": run[PCT].mean() for s, run in runs.items()},
                     **{f"air_{s}": (run[AIR_M3].mean() / runs[0][AIR_M3].mean() - 1) * 100
                        for s, run in runs.items() if s}})
    table = pd.DataFrame(rows).set_index("arm")
    check_published("Noise table", {f"{arm}|{s}": table.loc[arm, f"pct_{s}"] for arm in NOISE_ROWS
                                    for s in (0, *NOISE_LEVELS)}, NOISE_PUBLISHED)
    return table


def table_noise_latex(table: pd.DataFrame) -> str:
    """Time above the limit under sensor noise, and the outdoor air each arm spent on it."""
    from simventurebench.analysis.day_sets import NOISE_LEVELS  # lazy: heavy imports
    levels = (0, *NOISE_LEVELS)
    names = {**TEX_LABELS, "tuner_rules": r"\arm{LLM-Tuner}'s rules as code"}
    lines = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\hline",
             r" & \multicolumn{4}{c}{Time above the limit [\%]} & \multicolumn{3}{c}{Outdoor air [\%]} \\",
             "Noise, standard deviation [ppm] & " + " & ".join(str(s) for s in levels) + " & "
             + " & ".join(str(s) for s in NOISE_LEVELS) + r" \\ \hline"]
    for arm, row in table.iterrows():
        cells = [names[arm]] + [f"{row[f'pct_{s}']:.2f}" for s in levels] + [signed_tex(row[f"air_{s}"], 0)
                                                                              for s in NOISE_LEVELS]
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines + [r"\hline", r"\end{tabular}"]) + "\n"


#: The rule table shown in the main text: what LLM-Rules wrote for the open office in the night after
#: day 98 of its run of record, in force on the last protocol day (a log record holds a day's results
#: and the table written that night).
RULES_EXAMPLE = {"run": "llm_rules", "room": 1, "night_after_day": 98}


def table_rules_example_latex() -> tuple[str, str]:
    """One rule table of LLM-Rules by CO2 band, with its period overrides; also the model's stated reason."""
    log = RESULTS / RULES_EXAMPLE["run"] / "strategy_log.jsonl"
    record = next(entry for entry in map(json.loads, log.read_text().splitlines())
                  if entry["day"] == RULES_EXAMPLE["night_after_day"] and entry["room"] == RULES_EXAMPLE["room"])
    tables = {"Whole day": record["rules"]}
    tables.update({label.replace("_", " ").capitalize(): rules for label, rules in record["time_overrides"].items()})
    ceilings = sorted({rule["co2_ceiling"] for rules in tables.values() for rule in rules})
    rate = lambda rules, upper: next(rule["ach"] for rule in rules if rule["co2_ceiling"] >= upper)
    lines = [r"\begin{tabular}{@{}l" + "r" * len(tables) + "@{}}", r"\hline",
             r"CO$_2$ [ppm] & " + " & ".join(f"{name} [ACH]" for name in tables) + r" \\ \hline"]
    for i, ceiling in enumerate(ceilings):
        if i == 0:
            band = f"below {ceiling:.0f}"
        elif i == len(ceilings) - 1:
            band = f"above {ceilings[i - 1]:.0f}"  # the last rule is the catch-all
        else:
            band = f"{ceilings[i - 1]:.0f}--{ceiling:.0f}"
        lines.append(band + " & " + " & ".join(f"{rate(rules, ceiling):.2f}" for rules in tables.values()) + r" \\")
    reason = record["reasoning"].split(". ")[0].rstrip(".") + "."
    return "\n".join(lines + [r"\hline", r"\end{tabular}"]) + "\n", reason


# ── Fig. 1 ───────────────────────────────────────────────────────────────────
Y_LINEAR_THRESHOLD = 0.1  # symlog: linear below 0.1 %, so zero-exceedance arms still sit on the axis
Y_TICKS = (0, 0.1, 0.3, 1, 3, 10, 30)
FIG1_SIZE_IN = (5.6, 4.9)  # ~1.5-column Elsevier width; taller since the legend sits below the axes
LABEL_SIZE = 10
#: The paper prints figures 5.4 in wide (elsarticle preprint, 12 pt): each is drawn at most ~1.4x that,
#: so that its smallest type prints at about 7 pt.
TICK_SIZE, AXIS_LABEL_SIZE, LEGEND_SIZE = 9.5, 10, 9.5
#: Label placement per arm, in points from the marker: (dx, dy, alignment, leader line).
#: Set by eye on the rendered figure.
LABEL_OFFSETS: dict[str, tuple[float, float, str, bool]] = {
    "llm_step": (-8, 0, "right", False),
    "llm_lessons": (8, 0, "left", False),
    "llm_tuner": (30, 9, "left", True),
    "mpc_forecast": (30, 7, "left", True),
    "occupancy_aware": (-9, -2, "right", False),
    "pid_derived": (-9, -7, "right", False),
    "llm_rules": (24, -14, "left", True),
    "p_only": (-4, 24, "right", False),
    "linear_dcv": (4, 10, "left", False),
    RL_ARM: (10, 15, "left", True),
}
DEFAULT_OFFSET = (7.0, 0.0, "left", False)
#: The one sweep drawn: PID-Derived over its operating target, the protocol's yardstick.
SWEPT_ARM = BASELINE
#: A muted label at the sweep's upper end, so that the direction of the knob reads without the
#: caption: (text, dx, dy, alignment, leader line). The lower end (915 ppm) sits in the crowded
#: corner of the inset frame, where no label fits; the caption names it.
SWEEP_END_LABELS = {
    (BASELINE, "_target1215"): ("target 1215 ppm", 6, 0, "left", False),
}
SWEEP_ALPHA = 0.45
FURTHER_SETS = ("v2", "v3", "v4", "v5")


@dataclass(frozen=True)
class AirAxis:
    """The Pareto figure's x-axis: which air column, its label, and the labels placed for it."""
    column: str
    label: str
    offsets: dict[str, tuple[float, float, str, bool]]
    sweep_labels: dict[tuple[str, str], tuple[str, float, float, str, bool]]


#: Fig. 1: m³, each room counts by its volume (lead axis since 2026-09-29).
M3_AXIS = AirAxis(AIR_M3, "Outdoor air [m³ per room-day]", LABEL_OFFSETS, SWEEP_END_LABELS)


def score_fronts() -> pd.DataFrame:
    """Mean % above the limit and air of every sweep point, scored like the main table."""
    runs, index = {}, []
    for arm, suffixes in FRONTS.items():
        spec = CLASSICAL_ARMS[arm]
        for suffix in suffixes:
            runs[f"{arm}{suffix}"] = load_run(str(RESULTS / f"{spec.subdir}{suffix}"),
                                              prefix=f"{spec.tag}_", rooms=ROOMS)
            index.append((arm, suffix))
    # The binned columns need the clairvoyant; these two axes do not.
    _, daily = compute_kpis(runs, co2_limit=CO2_SCORING_LIMIT)
    means = daily.groupby("run")[[PCT, AIR, AIR_M3]].mean()
    fronts = pd.DataFrame([{"arm": arm, "suffix": suffix, **means.loc[f"{arm}{suffix}"]}
                           for arm, suffix in index])
    for arm, suffix, pct, air in FRONT_ANCHORS:
        row = fronts[(fronts.arm == arm) & (fronts.suffix == suffix)].iloc[0]
        if abs(row[PCT] - pct) > ANCHOR_TOLERANCE or abs(row[AIR] - air) > ANCHOR_TOLERANCE:
            sys.exit(f"{arm}{suffix}: scored {row[PCT]:.3f} % / {row[AIR]:.3f}, published {pct} / {air}")
    return fronts


def pareto_front(points: pd.DataFrame, x: str = AIR) -> list[str]:
    """Arms that no other arm matches or beats on both axes, by increasing air."""
    def dominated(arm: str) -> bool:
        others, (air, pct) = points.drop(arm), points.loc[arm, [x, PCT]]
        no_worse = (others[x] <= air) & (others[PCT] <= pct)
        return bool((no_worse & ((others[x] < air) | (others[PCT] < pct))).any())
    return sorted((arm for arm in points.index if not dominated(arm)), key=lambda a: points.loc[a, x])


def knee(points: pd.DataFrame, front: list[str], x: str = AIR) -> str:
    """The rule fixed in advance: min-max normalise across the front, nearest the utopia corner."""
    sub = points.loc[front, [x, PCT]]
    span = (sub.max() - sub.min()).replace(0, 1)
    return (((sub - sub.min()) / span) ** 2).sum(axis=1).idxmin()


def style_axes(ax: plt.Axes, xlabel: str) -> None:
    """Recessive hairline grid and rules; symlog y so zero and 30 % share one axis."""
    ax.set_yscale("symlog", linthresh=Y_LINEAR_THRESHOLD, linscale=0.6)
    ax.set_yticks(Y_TICKS, [f"{t:g}" for t in Y_TICKS])
    ax.set_ylim(-0.02, 60)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS_RULE)
    ax.tick_params(colors=INK_SECONDARY, labelsize=TICK_SIZE, length=0)
    ax.set_xlabel(xlabel, color=INK, fontsize=AXIS_LABEL_SIZE)
    ax.set_ylabel("Working time above 1215 ppm [%]", color=INK, fontsize=AXIS_LABEL_SIZE)


def draw_sweep(ax: plt.Axes, fronts: pd.DataFrame, axis: AirAxis) -> None:
    """PID-Derived's target sweep, as a quiet curve in its colour, its ends labelled."""
    sweep = fronts[fronts.arm == SWEPT_ARM]
    ax.plot(sweep[axis.column], sweep[PCT], color=STYLE[SWEPT_ARM].colour, alpha=SWEEP_ALPHA, linewidth=1.2,
            marker="o", markersize=3, solid_capstyle="round", zorder=1)
    for (arm, suffix), (text, dx, dy, align, leader) in axis.sweep_labels.items():
        end = fronts[(fronts.arm == arm) & (fronts.suffix == suffix)].iloc[0]
        ax.annotate(text, (end[axis.column], end[PCT]), xytext=(dx, dy), textcoords="offset points",
                    ha=align, va="center", fontsize=8.5, color=INK_SECONDARY,
                    arrowprops=dict(arrowstyle="-", color=AXIS_RULE, linewidth=0.6, shrinkA=2, shrinkB=3)
                    if leader else None)


def draw_arms(ax: plt.Axes, points: pd.DataFrame, front: list[str], axis: AirAxis,
              unlabelled: tuple[str, ...] = ()) -> None:
    """Arm markers in their styles, the non-dominated staircase and the labels (except ``unlabelled``)."""
    stair = points.loc[front]
    x = axis.column
    ax.plot(stair[x], stair[PCT], drawstyle="steps-post", color=INK_SECONDARY, linewidth=0.9, zorder=2)
    for arm, row in points.iterrows():
        mark(ax, arm, row[x], row[PCT], zorder=4)
        if arm in unlabelled:
            continue
        dx, dy, align, leader = axis.offsets.get(arm, DEFAULT_OFFSET)
        ax.annotate(LABELS[arm], (row[x], row[PCT]), xytext=(dx, dy), textcoords="offset points", ha=align,
                    va="center", fontsize=LABEL_SIZE, color=INK,
                    arrowprops=dict(arrowstyle="-", color=AXIS_RULE, linewidth=0.6, shrinkA=1, shrinkB=5)
                    if leader else None)


def draw_replicates(ax: plt.Axes, replicates: pd.DataFrame, x: str) -> None:
    """RL-PPO's ten trained policies, small and pale in its style."""
    runs = replicates[replicates.run.isin(RL_REPLICATES)].groupby("run")[[PCT, x]].mean()
    mark(ax, RL_ARM, runs[x], runs[PCT], size=16, alpha=0.45, zorder=3)


def draw_further_sets(ax: plt.Axes, per_set: dict[str, dict[str, pd.DataFrame]], drawn: list[str]) -> None:
    """Every drawn arm on the four further day sets, small and pale in its style (air in m³)."""
    from simventurebench.analysis.day_sets import PER_ROOM  # lazy: heavy imports
    for name in FURTHER_SETS:
        for arm in drawn:
            run = per_set[name].get(PER_ROOM if arm == ORACLE else arm)
            if run is not None:
                mark(ax, arm, run[AIR_M3].mean(), run[PCT].mean(), size=16, alpha=0.45, zorder=3)


#: Fig. 3 (b), the leading arms: data window and per-arm label offsets in points, set by eye on the
#: rendered figure; FIG1_TWO_PANEL_SIZE_IN holds panels (a) and (b) side by side.
ZOOM_WINDOW = ((1300.0, 2000.0), (-0.01, 0.3))
FIG1_TWO_PANEL_SIZE_IN = (7.4, 4.6)
ZOOM_LEADER_ARMS = ("mpc_forecast", "llm_tuner", RL_ARM, "llm_rules", "pid_derived", "occupancy_aware", ORACLE)  # named in (b)
ZOOM_OFFSETS: dict[str, tuple[float, float, str]] = {
    "mpc_forecast": (7, 0, "left"), "occupancy_aware": (7, 0, "left"), "llm_tuner": (-7, -3, "right"),
    "pid_derived": (7, 0, "left"), RL_ARM: (7, 0, "left"), "llm_rules": (7, 0, "left"), ORACLE: (7, -8, "left"),
}


#: A white halo behind a label, so that the pale sweep line does not run through its letters.
HALO = dict(boxstyle="round,pad=0.12", facecolor=SURFACE, edgecolor="none", alpha=0.85)


def draw_zoom(ax: plt.Axes, zoom: plt.Axes, points: pd.DataFrame, fronts: pd.DataFrame, axis: AirAxis) -> None:
    """Panel (b): the leading arms on a linear scale, LLM-Tuner on PID-Derived's target sweep."""
    from simventurebench.analysis.controls import AIR as AIR_COLUMN, ISO_AIR_TARGET, SWEEP_TARGETS, pid_at
    (x_low, x_high), (y_low, y_high) = ZOOM_WINDOW
    fine = {target: pid_at(target) for target in SWEEP_TARGETS}  # the measured sweep, not an interpolation
    sweep = pd.concat([fronts.loc[fronts.arm == BASELINE, [axis.column, PCT]],
                       pd.DataFrame({axis.column: [run[AIR_COLUMN].mean() for run in fine.values()],
                                     PCT: [run[PCT].mean() for run in fine.values()]})]).sort_values(axis.column)
    zoom.plot(sweep[axis.column], sweep[PCT], color=STYLE[BASELINE].colour, alpha=SWEEP_ALPHA, linewidth=1.0,
              marker="o", markersize=3, zorder=1)
    for arm, (dx, dy, align) in ZOOM_OFFSETS.items():
        row = points.loc[arm]
        mark(zoom, arm, row[axis.column], row[PCT], zorder=3)
        zoom.annotate(LABELS[arm], (row[axis.column], row[PCT]), xytext=(dx, dy), textcoords="offset points",
                      ha=align, va="center", fontsize=LABEL_SIZE, color=INK, bbox=HALO, zorder=2)
    shifted = fine[ISO_AIR_TARGET]
    shifted_point = (shifted[AIR_COLUMN].mean(), shifted[PCT].mean())
    zoom.scatter(*shifted_point, s=44, marker="o", facecolors=SURFACE, edgecolors=STYLE[BASELINE].colour,
                 linewidths=1.3, zorder=3)
    zoom.annotate(f"{LABELS[BASELINE]},\ntarget {ISO_AIR_TARGET} ppm", shifted_point, xytext=(8, 9),
                  textcoords="offset points", ha="left", va="center", fontsize=8.5, color=INK_SECONDARY)
    zoom.set_xlim(x_low, x_high)
    zoom.set_ylim(y_low, y_high)
    zoom.grid(True, color=GRID, linewidth=0.6)
    zoom.set_axisbelow(True)
    zoom.tick_params(labelsize=TICK_SIZE, colors=INK_SECONDARY, length=0)
    for side in ("top", "right"):
        zoom.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        zoom.spines[side].set_color(AXIS_RULE)
    zoom.set_xlabel(axis.label, color=INK, fontsize=AXIS_LABEL_SIZE)
    zoom.set_ylabel("Working time above 1215 ppm [%]", color=INK, fontsize=AXIS_LABEL_SIZE)
    zoom.set_title("(b) Leading arms, linear scale", loc="left", fontsize=AXIS_LABEL_SIZE, color=INK)
    ax.set_title("(a) All arms", loc="left", fontsize=AXIS_LABEL_SIZE, color=INK)
    ax.indicate_inset((x_low, y_low, x_high - x_low, y_high - y_low), edgecolor=AXIS_RULE, alpha=0.9)


def legend(ax: plt.Axes, further_sets: bool = False) -> None:
    """Family shapes, then the line meanings, below the axes (below both panels with ``further_sets``)."""
    small = dict(linestyle="", markersize=4, markeredgewidth=0, alpha=0.6)
    handles = [Line2D([], [], marker=shape, color=INK_SECONDARY, linestyle="", markersize=7,
                      markeredgecolor=SURFACE, label=name) for shape, name in FAMILY_SHAPES]
    handles += [Line2D([], [], color=STYLE[SWEPT_ARM].colour, alpha=SWEEP_ALPHA, linewidth=1.2, marker="o",
                       markersize=3, label=f"{LABELS[SWEPT_ARM]} swept over its target"),
                Line2D([], [], color=INK_SECONDARY, linewidth=0.9, label="Not dominated at the 1000 ppm target"),
                Line2D([], [], marker=STYLE[RL_ARM].marker, color=STYLE[RL_ARM].colour,
                       label=f"{LABELS[RL_ARM]}, {len(RL_REPLICATES)} trained policies", **small)]
    if further_sets:
        handles.append(Line2D([], [], marker="o", color=INK_SECONDARY, label="Further day sets 2 to 5", **small))
        ax.figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=3,
                         fontsize=LEGEND_SIZE, frameon=False, labelcolor=INK, columnspacing=1.2, handletextpad=0.5)
        return
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=3, fontsize=LEGEND_SIZE,
              frameon=False, labelcolor=INK)


#: The order Fig. 1 draws the arms in, which decides which marker lies on top where two overlap.
# shortcut: the order of the published figure (alphabetical by the keys before the rename of
# 2026-12-04), kept so that the figure rebuilds byte-identical; a new figure may use any order.
FIG1_DRAW_ORDER: tuple[str, ...] = (
    "occupancy_aware", "linear_dcv", "fixed_rate", "llm_lessons", "llm_rules", "llm_tuner", "llm_step",
    "mpc_forecast", "p_only", "pid_derived", "pid_per_room", "rl_ppo", "vent_reset")


def figure1(main: pd.DataFrame, fronts: pd.DataFrame, replicates: pd.DataFrame, axis: AirAxis = M3_AXIS,
            per_set: dict[str, dict[str, pd.DataFrame]] | None = None) -> tuple[plt.Figure, list[str], str]:
    """The Pareto figure on one air axis, its non-dominated arms, and the knee.

    With ``per_set`` (the arms of :func:`simventurebench.analysis.day_sets.arms_on` by day set),
    the figure adds every arm on the further day sets and panel (b), the leading arms.
    """
    points = main.groupby("run")[[PCT, axis.column]].mean().reindex(FIG1_DRAW_ORDER).dropna(how="all")
    points["family"] = main.groupby("run")["family"].first()
    implementable = points[points.family != "reference"]
    front = pareto_front(implementable, axis.column)
    knee_arm = knee(implementable, front, axis.column)
    plt.rcParams["font.family"] = "Arial"
    if per_set is not None:
        fig, (ax, zoom) = plt.subplots(1, 2, figsize=FIG1_TWO_PANEL_SIZE_IN, gridspec_kw={"width_ratios": (1.3, 1)})
    else:
        fig, ax = plt.subplots(figsize=FIG1_SIZE_IN)
    style_axes(ax, axis.label)
    draw_sweep(ax, fronts, axis)
    draw_replicates(ax, replicates, axis.column)
    if per_set is not None:
        draw_further_sets(ax, per_set, list(points.index))
    # With the zoom drawn, the arms it names lose their leader labels, which would cross its frame.
    draw_arms(ax, points, front, axis, ZOOM_LEADER_ARMS if per_set is not None else ())
    if per_set is not None:
        draw_zoom(ax, zoom, points, fronts, axis)
    legend(ax, further_sets=per_set is not None)
    fig.tight_layout()
    return fig, front, knee_arm



# ── Shared ───────────────────────────────────────────────────────────────────
def check_published(what: str, built: dict[str, float], published: dict[str, str]) -> None:
    """Stop unless built values match figures printed elsewhere, to their printed digits."""
    for key, figure in published.items():
        decimals = len(figure.split(".")[1]) if "." in figure else 0
        if abs(built[key] - float(figure)) > 0.5 * 10 ** -decimals:
            sys.exit(f"{what} {key}: built {built[key]:.4f}, published {figure}")


def new_axes(size: tuple[float, float], ncols: int = 1, **kwargs) -> tuple[plt.Figure, np.ndarray]:
    """A figure in the house style: Arial, recessive hairline grid, no top/right rules."""
    plt.rcParams["font.family"] = "Arial"
    fig, axes = plt.subplots(1, ncols, figsize=size, squeeze=False, **kwargs)
    for ax in axes.flat:
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS_RULE)
        ax.tick_params(colors=INK_SECONDARY, labelsize=8, length=0)
    return fig, axes[0]


# ── Fig. A: the course over the 100 days ─────────────────────────────────────
BLOCK_DAYS = 20
FIG_A_SIZE_IN = (6.6, 3.4)
FIG_A_Y_MAX = 11.5  # headroom so the legend clears LLM-Step's 9 % daily spikes
#: LLM-Lessons' published 20-day block means (the arm of record since 2026-09-25).
LOOP_BLOCKS = {"0": "1.68", "1": "1.20", "2": "0.91", "3": "1.93", "4": "1.68"}
#: Left panel: the per-step arms beside PID-Derived, daily and in 20-day blocks.
FIG_A_PER_STEP = ("pid_derived", "llm_step", "llm_lessons")
#: Right panel: the overnight arms, whose block means stay below 0.25 %, beside PID-Derived.
FIG_A_OVERNIGHT = ("pid_derived", "llm_tuner", "llm_rules")
FIG_A_OVERNIGHT_Y_MAX = 0.25
DAILY_ALPHA = 0.3


def figure_a(main: pd.DataFrame) -> plt.Figure:
    """Time above the limit over the 100 days: per-step arms left, overnight arms right."""
    per_day = main.groupby(["run", "day"])[PCT].mean().unstack(0)
    blocks = per_day.groupby(per_day.index // BLOCK_DAYS).mean()
    check_published("LLM-Lessons block", {str(b): v for b, v in blocks["llm_lessons"].items()}, LOOP_BLOCKS)
    fig, axes = new_axes(FIG_A_SIZE_IN, ncols=2, gridspec_kw={"width_ratios": (3, 2)})
    for arm in FIG_A_PER_STEP:
        axes[0].plot(per_day.index, per_day[arm], color=STYLE[arm].colour, alpha=DAILY_ALPHA, linewidth=0.8,
                     zorder=2)
        draw_blocks(axes[0], arm, blocks[arm])
    for arm in FIG_A_OVERNIGHT:
        draw_blocks(axes[1], arm, blocks[arm])
    panels = ((axes[0], FIG_A_Y_MAX, "Per-step arms, daily and 20-day means"),
              (axes[1], FIG_A_OVERNIGHT_Y_MAX, f"Overnight arms, {BLOCK_DAYS}-day means"))
    for ax, y_max, title in panels:
        ax.set_xlim(0, N_DAYS + 26)  # room for the labels at the right end
        ax.set_xticks(range(0, N_DAYS + 1, BLOCK_DAYS))
        ax.set_ylim(0, y_max)
        ax.set_xlabel("Day of the 100-day protocol", color=INK, fontsize=9.5)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
        ax.tick_params(labelsize=9)
    axes[1].set_ylim(bottom=-0.008)  # blocks at exactly 0 % stay visible above the axis rule
    axes[0].set_ylabel("Working time above 1215 ppm [%]", color=INK, fontsize=9.5)
    handles = [Line2D([], [], color=INK_SECONDARY, alpha=DAILY_ALPHA + 0.1, linewidth=0.8, label="Daily, 4-room mean"),
               Line2D([], [], color=INK_SECONDARY, linewidth=2.2, label=f"{BLOCK_DAYS}-day mean")]
    axes[0].legend(handles=handles, loc="upper right", fontsize=9, frameon=False, bbox_to_anchor=(0.84, 1.0),
                   labelcolor=INK)
    fig.tight_layout()
    return fig


def draw_blocks(ax: plt.Axes, arm: str, blocks: pd.Series) -> None:
    """One arm's 20-day block means as flat segments in its style, a marker at each centre, its name at the end."""
    style = STYLE[arm]
    for block, value in blocks.items():
        start = block * BLOCK_DAYS
        ax.plot([start, start + BLOCK_DAYS - 1], [value, value], color=style.colour, linewidth=2.2,
                linestyle=style.linestyle, solid_capstyle="round", dash_capstyle="round", zorder=3)
        mark(ax, arm, start + (BLOCK_DAYS - 1) / 2, value, size=26, zorder=4)
    ax.annotate(LABELS[arm], (N_DAYS - 1, blocks.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color=INK)


# ── Fig. B: the nightly reflection ───────────────────────────────────────────
E3_TABLE = RESULTS / "reflection_test" / "daily_kpis.csv"
E3_MODELS = (("ministral-8b", "full"), ("qwen3.5-9b", "none"))
MODEL_LABELS = {"ministral-8b": "Ministral 8B", "qwen3.5-9b": "Qwen3.5 9B"}  #: as the text names them
CELL_LABELS = {key: cell.label for key, cell in arms.ABLATION_CELLS.items()}
#: The variants shown: what the reflector is told, from the most to the least.
SHOWN_CELLS: tuple[str, ...] = arms.REPORTED_CELLS
#: The reflection test's published table, mean over 4 rooms x 10 days x 3 windows.
E3_PUBLISHED = {"ministral-8b|full_findings|pct": "2.68", "ministral-8b|full_findings|air": "10.39",
                "ministral-8b|nobody_detects|pct": "14.76", "qwen3.5-9b|nobody_detects|pct": "34.39",
                "qwen3.5-9b|nobody_detects|air": "5.04", "qwen3.5-9b|verdict_only|pct": "18.21"}


def e3_cells() -> pd.DataFrame:
    """Per model and variant: mean over windows, and the lowest and highest window."""
    daily = pd.read_csv(E3_TABLE)
    daily[["model", "cell", "window"]] = daily["run"].str.split("|", expand=True)
    per_window = daily.groupby(["model", "cell", "window"])[[PCT, AIR, AIR_M3]].mean()
    cells = per_window.groupby(["model", "cell"]).agg(["mean", "min", "max"])
    built = {f"{m}|{c}|{k}": cells.loc[(m, c), (col, "mean")]
             for m, _ in E3_MODELS for c in SHOWN_CELLS for k, col in (("pct", PCT), ("air", AIR))}
    check_published("E3", built, E3_PUBLISHED)
    return cells


def figure_b() -> plt.Figure:
    """Two panels sharing the variant axis: time above the limit, and the air it cost."""
    cells = e3_cells()
    style = STYLE["llm_lessons"]  # every variant is LLM-Lessons' nightly reflection
    fig, axes = new_axes((5.8, 2.6), ncols=2, sharey=True)
    rows = {cell: row for row, cell in enumerate(reversed(SHOWN_CELLS))}
    for ax, (kpi, title) in zip(axes, ((PCT, "Working time above 1215 ppm [%]"),
                                      (AIR_M3, "Outdoor air [m³ per room and day]"))):
        for offset, (model, fill) in zip((0.14, -0.14), E3_MODELS):
            for cell, row in rows.items():
                mean, low, high = (cells.loc[(model, cell), (kpi, stat)] for stat in ("mean", "min", "max"))
                ax.plot([low, high], [row + offset] * 2, color=style.colour, linewidth=1.3, zorder=2)
                ax.scatter(mean, row + offset, s=46, marker=style.marker, zorder=3, linewidths=1.4,
                           facecolors=style.colour if fill == "full" else SURFACE, edgecolors=style.colour)
        ax.set_xlabel(title, color=INK, fontsize=9.5)
        ax.set_xlim(left=0)
        ax.tick_params(labelsize=9)
    axes[0].set_yticks(list(rows.values()), [CELL_LABELS[c] for c in rows], fontsize=9.5, color=INK)
    axes[0].set_ylim(-0.6, len(rows) - 0.4)
    handles = [Line2D([], [], marker=style.marker, linestyle="", markersize=6.5, markeredgewidth=1.4,
                      color=style.colour, markerfacecolor=style.colour if fill == "full" else SURFACE,
                      label=MODEL_LABELS[model]) for model, fill in E3_MODELS]
    handles.append(Line2D([], [], color=style.colour, linewidth=1.3, label="Range over 3 windows"))
    axes[0].legend(handles=handles, loc="upper right", fontsize=8.5, frameon=False, labelcolor=INK)
    fig.tight_layout()
    return fig


# ── Fig. C: the PI gain landscape ────────────────────────────────────────────
#: Exceedance bins, ordinal: the grey ordinal ramp, whose lightest bin still clears 2:1 against the
#: surface; grey, so that the arms' colours stay for the markers.
EXCEEDANCE_BINS = (0, 1e-9, 0.1, 1, 5, 20, 100)
EXCEEDANCE_LABELS = ("0", "≤ 0.1", "0.1–1", "1–5", "5–20", "> 20")
PI_TAU_TICKS = (8, 32, 128, 520)  # every other grid column, so four panels stay legible
EXCEEDANCE_RAMP = GREY_ORDINAL


def pi_landscape() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean % above the limit per room over the PI (k_d = 0) slice of the PID gain grid, and the SIMC run."""
    daily = daily_axes()
    simc = daily[daily["run"] == SIMC].groupby("room")[PCT].mean()
    grid = daily[daily["run"] != SIMC].copy()
    grid[["tau_i", "kp", "kd_mode"]] = pd.DataFrame(grid["run"].tolist(), index=grid.index)
    landscape = grid[grid.kd_mode == "kd_zero"].groupby(["room", "tau_i", "kp"])[[PCT, AIR]].mean()
    return landscape.reset_index(), simc


def log_edges(values: np.ndarray) -> np.ndarray:
    """Cell edges at geometric midpoints, so a log axis gives each grid value its own cell."""
    mids = np.sqrt(values[:-1] * values[1:])
    return np.concatenate([[values[0] ** 2 / mids[0]], mids, [values[-1] ** 2 / mids[-1]]])


def figure_c(main: pd.DataFrame) -> plt.Figure:
    """Per room, largest first: the PI landscape, with PID-Derived's gains, LLM-Tuner's and the best PI cell."""
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch, Rectangle
    landscape, simc = pi_landscape()
    pid_rooms = main[main.run == BASELINE].groupby("room")[PCT].mean()
    check_published("SIMC vs pid_derived", simc.to_dict(), {r: f"{v:.9f}" for r, v in pid_rooms.items()})
    tuner = pd.read_csv(RESULTS / "llm_tuner" / "param_history.csv")  # the tuner of record
    tuner_final = tuner[tuner.day == tuner.day.max()].set_index("room")
    simc_tau, simc_kp, _ = simc_grid_key()
    cmap, norm = ListedColormap(EXCEEDANCE_RAMP), BoundaryNorm(EXCEEDANCE_BINS, len(EXCEEDANCE_RAMP))
    rooms = sorted(ROOMS, key=lambda r: -ROOM_VOLUMES[r])
    fig, axes = new_axes((7.0, 2.35), ncols=len(rooms), sharey=True)
    for ax, room in zip(axes, rooms):
        cell = landscape[landscape.room == room].pivot(index="kp", columns="tau_i", values=PCT)
        taus, kps = cell.columns.to_numpy(float), cell.index.to_numpy(float)
        ax.pcolormesh(log_edges(taus), log_edges(kps), cell.to_numpy(), cmap=cmap, norm=norm,
                      edgecolors=SURFACE, linewidth=0.8)
        best = landscape[landscape.room == room].sort_values([PCT, AIR]).iloc[0]
        t, k = np.searchsorted(taus, best.tau_i), np.searchsorted(kps, best.kp)
        ex, ey = log_edges(taus), log_edges(kps)
        ax.add_patch(Rectangle((ex[t], ey[k]), ex[t + 1] - ex[t], ey[k + 1] - ey[k], fill=False,
                               edgecolor=INK, linewidth=1.3, zorder=4))
        mark(ax, BASELINE, simc_tau, simc_kp, size=46, zorder=5)
        final = tuner_final.loc[room]
        mark(ax, "llm_tuner", final.tau_i_min, final.kp_magnitude, size=46, zorder=5)
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.set_xticks(PI_TAU_TICKS, [f"{t:g}" for t in PI_TAU_TICKS])
        ax.set_yticks(kps, [f"{k:.4f}".rstrip("0") for k in kps])
        ax.minorticks_off()
        ax.grid(False)
        ax.set_title(f"Room {room} · {ROOM_VOLUMES[room]:.0f} m³", fontsize=8, color=INK)
        ax.set_xlabel(r"$\tau_i$ [min]", color=INK, fontsize=8)
    axes[0].set_ylabel(r"$|k_p|$", color=INK, fontsize=8)
    handles = [Patch(color=c, label=l) for c, l in zip(EXCEEDANCE_RAMP, EXCEEDANCE_LABELS)]
    handles += [arm_handle(BASELINE, markersize=6, markeredgewidth=1.0),
                arm_handle("llm_tuner", markersize=6, markeredgewidth=1.0),
                Patch(facecolor="none", edgecolor=INK, label="Best PI cell")]
    handles[-3].set_label(f"{LABELS[BASELINE]} (SIMC gains)")
    handles[-2].set_label(f"{LABELS['llm_tuner']}, day 99")
    fig.legend(handles=handles, loc="lower center", ncols=9, fontsize=6.5, frameon=False,
               title=r"% of working time above 1215 ppm, PI slice ($k_d = 0$)", title_fontsize=7,
               bbox_to_anchor=(0.5, -0.02), handlelength=1.2, columnspacing=0.9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    return fig


# ── Fig. E: where the energy goes ────────────────────────────────────────────
#: The parts of each bar, left to right, light to dark: YlGnBu at 0.43, 0.62 and 0.88, the lightest at
#: 2.1:1 against the surface. The darkest is the switching cost.
ENERGY_PARTS = (("thermal_kwh", "Conditioning (scales with m³ of air)", "#63c3bf"),
                ("fan_const_kwh", "Fan, same air at a constant rate", "#1f93c0"),
                ("switching_kwh", "Fan, extra from switching", "#233390"))
#: The energy split's published figures, per room-day means.
E8_PUBLISHED = {"mpc_forecast|thermal_kwh": "5.58", "pid_derived|fan_premium_pct": "79"}


def figure_e() -> plt.Figure:
    """Each arm's derived energy split three ways, cheapest on top."""
    runs, family = load_arms()
    split = per_arm(with_table(split_all(runs), family))
    check_published("E8", {key: split.loc[tuple(key.split("|"))] for key in E8_PUBLISHED}, E8_PUBLISHED)
    split["switching_kwh"] = split.fan_kwh - split.fan_const_kwh
    fig, (ax,) = new_axes((5.0, 3.8))
    rows = np.arange(len(split))[::-1]
    left = np.zeros(len(split))
    for column, label, colour in ENERGY_PARTS:
        ax.barh(rows, split[column], left=left, height=0.62, color=colour, edgecolor=SURFACE,
                linewidth=0.6, label=label, zorder=2)
        left += split[column].to_numpy()
    ax.set_yticks(rows, [LABELS[arm] for arm in split.index], fontsize=9,
                  color=INK)
    ax.tick_params(axis="x", labelsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(left=0)
    ax.set_xlabel("Estimated energy [kWh per room and day]", color=INK, fontsize=9.5)
    ax.legend(loc="upper right", fontsize=8.5, frameon=False, labelcolor=INK)
    fig.tight_layout()
    return fig


# ── Fig. F: the RL arm's training ────────────────────────────────────────────
RL_MODELS = RESULTS / "rl_policies"
TRAINING_BIN_STEPS = 20_000  # ~364 episodes per point: the reward varies with the drawn room and target
#: Mean episode reward over the second half of training (the learning curve).
RL_PLATEAU = {"policy1": "-163.2", "policy2": "-178.5", "policy3": "-163.1", "policy4": "-181.1",
              "policy5": "-157.6", "policy6": "-158.0", "policy7": "-177.3", "policy8": "-158.2",
              "policy9": "-158.1", "policy10": "-157.7"}
#: The policies settle on three levels; one line-end label per level: (seeds, label, dy in points).
#: The upper two levels are 5 reward units apart, less than a line of text, so their labels part.
FIG_F_LEVELS = (((5, 6, 8, 9, 10), "Seeds 5, 6, 8, 9, 10", 8), ((1, 3), "Seeds 1, 3", 0),
                ((2, 4, 7), "Seeds 2, 4, 7", -3))


def training_curve(directory: Path) -> pd.Series:
    """Mean raw episode reward per full bin of environment steps, the parallel simulators pooled."""
    episodes = pd.concat(pd.read_csv(log, skiprows=1) for log in sorted(directory.glob("*.monitor.csv")))
    episodes = episodes.sort_values("t")
    steps = episodes.l.cumsum()
    curve = episodes.r.groupby((steps - 1) // TRAINING_BIN_STEPS).mean()
    return curve[curve.index < steps.iloc[-1] // TRAINING_BIN_STEPS]


def figure_f() -> plt.Figure:
    """Episode reward over training, for the ten policies of record."""
    curves = {f"policy{n}": training_curve(RL_MODELS / f"policy{n}") for n in RL_TRAINING_SEEDS}
    plateau = lambda curve: curve.iloc[len(curve) // 2:].mean()
    check_published("RL plateau", {run: plateau(curve) for run, curve in curves.items()}, RL_PLATEAU)
    fig, (ax,) = new_axes((5.6, 3.0))
    for curve in curves.values():
        x = (curve.index + 0.5) * TRAINING_BIN_STEPS / 1e6
        ax.plot(x, curve, color=STYLE[RL_ARM].colour, alpha=0.7, linewidth=1.1,
                solid_capstyle="round", zorder=3)
    for seeds, label, dy in FIG_F_LEVELS:
        level = np.mean([plateau(curves[f"policy{n}"]) for n in seeds])
        ax.annotate(label, (x[-1], level), xytext=(6, dy), textcoords="offset points", va="center",
                    fontsize=7.5, color=INK)
    ax.set_xlim(0, 1.25)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("Training steps [millions]", color=INK, fontsize=9)
    ax.set_ylabel("Mean episode reward", color=INK, fontsize=9)
    fig.tight_layout()
    return fig


# ── Fig. 2: one day under control ────────────────────────────────────────────
DAY_ROOMS = (6, 9)          # the two meeting rooms, where the arms differ on CO2; the day is chosen on both
DAY_ROOM_SHOWN = 6          # Fig. 2 shows the small meeting room
DAY_FIRST = N_DAYS // 2     # second half: the learning arms have had 50 nights
DAY_X_MIN, DAY_X_MAX = 450, 1050   # 07:30-17:30 [min]
#: Two panels of three lines: six crossing lines cannot be told apart in any palette
#: (checked over all pairs), three can; each triple passes in the registry's styles.
DAY_PANELS = (
    ("Classical and learning arms", ("pid_derived", "mpc_forecast", RL_ARM)),
    ("Language-model arms", ("llm_step", "llm_lessons", "llm_rules")),
)
#: The limit and the target as solid grey rules, so that no arm's line style stands for them.
REFERENCE_LINES = ((CO2_SCORING_LIMIT, INK_SECONDARY, "limit"), (CO2_OPERATING_TARGET, AXIS_RULE, "target"))


def typical_rl_policy() -> str:
    """The trained policy closest to the ten-policy mean in outdoor air."""
    air = pd.read_csv(REPLICATES_TABLE).groupby("run")[AIR_M3].mean()
    air = air[air.index.isin(RL_REPLICATES)]
    return (air - air.mean()).abs().idxmin()


def day_runs() -> dict[str, tuple]:
    """(co2, actions, people) of the six arms of Fig. 2; RL as its typical policy."""
    runs = {}
    for arm in ("pid_derived", "mpc_forecast"):
        spec = CLASSICAL_ARMS[arm]
        runs[arm] = load_run(str(RESULTS / spec.subdir), prefix=f"{spec.tag}_", rooms=ROOMS)
    runs[RL_ARM] = load_run(str(RL_REPLICATES[typical_rl_policy()]),
                            prefix=f"{CLASSICAL_ARMS[RL_ARM].tag}_", rooms=ROOMS)
    for arm in ("llm_step", "llm_lessons", "llm_rules"):
        directory, prefix = LLM_ARMS[arm]
        runs[arm] = load_run(str(directory), prefix=prefix, rooms=ROOMS)
    return runs


def representative_day(runs: dict[str, tuple]) -> int:
    """The day from DAY_FIRST on whose time above the limit is closest to the 100-day means.

    Distance: per arm and meeting room, |day - mean| in units of the arm's SD over days,
    summed. Chosen by rule so that the day shown is not picked by eye; ties go to the
    earliest day.
    """
    distance = pd.Series(0.0, index=range(N_DAYS))
    for co2, _, _ in runs.values():
        wh = [c for c in co2.columns if WH_START <= c <= WH_END]
        for room in DAY_ROOMS:
            pct = (co2.xs(room, level="room")[wh] > CO2_SCORING_LIMIT).mean(axis=1) * 100
            distance += (pct - pct.mean()).abs() / (pct.std() or 1.0)
    return int(distance.loc[DAY_FIRST:].idxmin())


def figure_day(runs: dict[str, tuple], room: int, day: int) -> plt.Figure:
    """CO2, ventilation rate and occupancy of six arms in one room on one day."""
    plt.rcParams["font.family"] = "Arial"
    fig, axes = plt.subplots(3, 2, figsize=(6.6, 4.6), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": (3, 2, 1), "hspace": 0.12, "wspace": 0.05})
    people = runs["pid_derived"][2].loc[(room, day)]
    for column, (title, series) in enumerate(DAY_PANELS):
        ax_co2, ax_vent, ax_people = axes[:, column]
        for arm in series:
            co2, actions, _ = runs[arm]
            style = STYLE[arm]
            ax_co2.plot(co2.columns, co2.loc[(room, day)], color=style.colour, linestyle=style.linestyle,
                        linewidth=1.6, label=LABELS[arm])
            ax_vent.step(actions.columns, actions.loc[(room, day)], where="post", color=style.colour,
                         linestyle=style.linestyle, linewidth=1.1)
        for level, colour, text in REFERENCE_LINES:
            ax_co2.axhline(level, color=colour, linewidth=0.9, zorder=1)
            if column == 0:
                ax_co2.annotate(text, (DAY_X_MIN, level), xytext=(3, 2), textcoords="offset points",
                                fontsize=8, color=INK_SECONDARY)
        ax_people.fill_between(people.index, people, step="post", color=MUTED, alpha=0.45, linewidth=0)
        ax_people.step(people.index, people, where="post", color=INK_SECONDARY, linewidth=0.8)
        ax_co2.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncols=2, fontsize=8.5, frameon=False,
                      labelcolor=INK, handlelength=2.2, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.2,
                      title=title, title_fontsize=9.5, alignment="left")
        ax_people.set_xlabel("Time of day", color=INK, fontsize=9.5)
    style_day_axes(axes)
    return fig


def style_day_axes(axes: np.ndarray) -> None:
    """House style, hour ticks and row labels for Fig. 2's grid of axes."""
    hours = range(8, 18, 2)
    for ax in axes.flat:
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS_RULE)
        ax.tick_params(colors=INK_SECONDARY, labelsize=8.5, length=0)
        ax.set_xlim(DAY_X_MIN, DAY_X_MAX)
        ax.set_xticks([60 * h for h in hours], [f"{h:02d}:00" for h in hours])
    for ax, label in zip(axes[:, 0], ("CO$_2$ [ppm]", "Ventilation\nrate [ACH]", "Occupants")):
        ax.set_ylabel(label, color=INK, fontsize=9.5)
    axes[1, 0].set_yticks(range(0, 5))
    axes[1, 0].set_ylim(-0.15, 4.25)
    axes[2, 0].set_ylim(bottom=0)


#: The graphical abstract's insets: the baseline against the per-step and the rule-writing LLM arm,
#: all three in Fig. 2, on Fig. 2's day in the small meeting room.
GA_ARMS = ("pid_derived", "llm_step", "llm_rules")
GA_ROOM = 6


def ga_traces(runs: dict[str, tuple], day: int) -> pd.DataFrame:
    """CO2 [ppm] of the graphical abstract's arms, 07:30-17:30, by minute of the day."""
    traces = pd.DataFrame({arm: runs[arm][0].loc[(GA_ROOM, day)] for arm in GA_ARMS})
    traces.index.name = "minute"
    return traces.loc[DAY_X_MIN:DAY_X_MAX].round(1)


# ── Fig. 4: where the differences live ───────────────────────────────────────
#: Rows: the arms of the main-text table without the reference, whose air is the denominator.
ROOM_ARMS = tuple(arm for arm in MAIN_TEXT_ORDER if arm != REFERENCE)
HEAT_GAMMA = 0.35           # compresses the top: most cells are below 1 %
HEAT_DARK_FROM = 0.67       # normalised value above which white text contrasts more than dark (YlGnBu)


def room_table(main: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per arm and room: % time above the limit, and outdoor air relative to the reference on the same days."""
    pct = main.pivot_table(index="run", columns="room", values=PCT, aggfunc="mean")
    air = main.pivot_table(index="run", columns="room", values=AIR_M3, aggfunc="mean")
    return pct.loc[list(ROOM_ARMS)], (air / air.loc[REFERENCE]).loc[list(ROOM_ARMS)]


def draw_heat(ax: plt.Axes, table: pd.DataFrame, ramp: tuple[str, ...], norm: Normalize, title: str,
              fmt: Callable[[float], str]) -> None:
    """One annotated heat map: one sequential ramp, value printed in every cell."""
    ax.imshow(table.values, cmap=LinearSegmentedColormap.from_list("ramp", ramp), norm=norm, aspect="auto")
    for (row, column), value in np.ndenumerate(table.values):
        ink = SURFACE if norm(value) > HEAT_DARK_FROM else INK
        ax.text(column, row, fmt(value), ha="center", va="center", fontsize=8.5, color=ink)
    ax.set_xticks(range(len(ROOMS)), [ROOM_NAMES[r].replace(" ", "\n")
                                      for r in ROOMS], fontsize=9, color=INK)
    ax.set_xticks(np.arange(-0.5, len(ROOMS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(table)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, loc="left", fontsize=9.5, color=INK)


def figure_rooms(main: pd.DataFrame) -> plt.Figure:
    """Arm x room: time above the limit (left) and air relative to the reference (right)."""
    plt.rcParams["font.family"] = "Arial"
    pct, air = room_table(main)
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.8, 4.8), sharey=True, gridspec_kw={"wspace": 0.06})
    draw_heat(left, pct, MAGNITUDE_RAMP, PowerNorm(HEAT_GAMMA, vmin=0.0, vmax=float(pct.values.max())),
              "Working time above 1215 ppm [%]",
              lambda v: "0" if v < 0.005 else f"{v:.2f}" if v < 10 else f"{v:.1f}")
    # Anchored at the reference's air (1.0): the ramp shows air beyond what the room needed.
    draw_heat(right, air, MAGNITUDE_RAMP, LogNorm(vmin=1.0, vmax=float(air.values.max()), clip=True),
              f"Outdoor air, multiple of {LABELS[REFERENCE]}",
              lambda v: f"{v:.2f}" if v < 10 else f"{v:.1f}")
    left.set_yticks(range(len(ROOM_ARMS)), [LABELS[a] for a in ROOM_ARMS], fontsize=9, color=INK)
    fig.subplots_adjust(left=0.22, right=0.99, top=0.93, bottom=0.1)
    return fig


def main() -> None:
    """Build the tables and figures into outputs/figures/."""
    from simventurebench.analysis.day_sets import DAY_SETS as SET_SUFFIXES, all_arms, arms_on  # lazy: heavy imports
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    main_table = pd.read_csv(MAIN_TABLE)
    pd.set_option("display.width", 220)

    table = table1(main_table)
    table.to_csv(OUT_DIR / "table1_main.csv")
    (OUT_DIR / "table1_main.tex").write_text(table1_latex(table))
    (OUT_DIR / "table_main_text.tex").write_text(table_main_text_latex(table))
    (OUT_DIR / "arm_colours.tex").write_text(arm_colours_tex())
    print(f"Table 1: {len(table)} arms, Holm over {table.p_holm.notna().sum()} comparisons with {BASELINE}")
    print(table.drop(columns=["family"]).round(3).to_string())

    per_set = {name: arms_on(suffix) for name, suffix in SET_SUFFIXES.items()}
    day_sets = all_arms(per_set)
    (OUT_DIR / "table_day_sets.tex").write_text(table_day_sets_latex(day_sets))
    print("\nDay-set table (pooled test of record: meeting rooms by room-day, Holm over the arms):")
    print(day_sets.round(3).to_string())
    noise = noise_table()
    (OUT_DIR / "table_noise.tex").write_text(table_noise_latex(noise))
    print("\nNoise table (time above the limit [%]; air against no noise [%]):")
    print(noise.round(3).to_string())
    rules_table, rules_reason = table_rules_example_latex()
    (OUT_DIR / "table_rules_example.tex").write_text(rules_table)
    print(f"Rule table example: {RULES_EXAMPLE}; stated reason: {rules_reason}")

    fronts, replicates = score_fronts(), pd.read_csv(REPLICATES_TABLE)
    fig, front, knee_arm = figure1(main_table, fronts, replicates, M3_AXIS, per_set=per_set)
    print(f"\nFig. 1 (air in m³): non-dominated {front}; knee {knee_arm}; sweeps match their published points")
    save(fig, "fig1_pareto")

    save(figure_a(main_table), "figA_learning_curve")
    save(figure_b(), "figB_reflector_ablation")
    save(figure_c(main_table), "figC_pi_landscape")
    save(figure_e(), "fig_energy_main")
    save(figure_f(), "figF_rl_training")
    runs = day_runs()
    day = representative_day(runs)
    save(figure_day(runs, DAY_ROOM_SHOWN, day), f"fig2_day_room{DAY_ROOM_SHOWN}")
    ga_traces(runs, day).to_csv(OUT_DIR / "ga_day_trace.csv")
    save(figure_rooms(main_table), "fig4_rooms")
    print(f"Fig. 2: day {day} (closest to the 100-day means from day {DAY_FIRST} on, rooms {DAY_ROOMS}), "
          f"room {DAY_ROOM_SHOWN}, "
          f"RL policy {typical_rl_policy()}; Fig. 4: arm x room")
    print("Figs. A, B, C, F and the energy figure: LLM-Lessons' blocks, the reflection table, PID-Derived's per-room figures, "
          "the energy split and the RL training plateaus reproduced")
    print(f"wrote {OUT_DIR}/ table1_main.{{csv,tex}}, table_main_text.tex, table_day_sets.tex, "
          "table_noise.tex, table_rules_example.tex, arm_colours.tex, ga_day_trace.csv "
          "and fig1, 2 (room 6), 4, A, B, C, F and fig_energy_main as pdf + png")


def save(fig: plt.Figure, name: str) -> None:
    """Write a figure as vector PDF for the paper and PNG for review."""
    for suffix in ("pdf", "png"):
        # No CreationDate: an unchanged figure rebuilds byte-identical, so git shows only real changes.
        metadata = {"CreationDate": None} if suffix == "pdf" else None
        fig.savefig(OUT_DIR / f"{name}.{suffix}", dpi=220, facecolor=SURFACE, bbox_inches="tight",
                    metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    main()
