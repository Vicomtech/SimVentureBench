"""Tables and verbatim prompts of the Supplementary Material, built from the run data.

Every table body is written to ``outputs/supplement/<name>.tex`` and every prompt to
``outputs/supplement/<name>.txt``; ``outputs/supplement.tex`` inputs them, so no
number in the Supplementary Material is typed by hand.

Run from the repo root::

    python -m simventurebench.analysis.supplement
"""
from __future__ import annotations

from simventurebench import paths
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


from simventurebench.llm import pid_tuner


from simventurebench.llm import prompts


from simventurebench.llm import schemas


from simventurebench.llm import strategist  # noqa: E402
from simventurebench.llm.strategy_controller import _default_strategy  # noqa: E402
from simventurebench import arms  # noqa: E402
from simventurebench.analysis.paired import holm  # noqa: E402,F401 (day_sets imports it from here)
from simventurebench.protocol.building import ROOM_DESIGN  # noqa: E402
from simventurebench.protocol.config import MEETING_ROOMS, ROOM_NAMES, ROOMS, TIMESTEP  # noqa: E402
from simventurebench.protocol.ventilation import (  # noqa: E402
    CO2_OPERATING_TARGET, CO2_SCORING_LIMIT, WH_END, WH_START)

LOG = logging.getLogger("supplement")
RESULTS = paths.RESULTS
OUT = paths.SUPPLEMENT
#: Nominal room volumes [m³], rounded to 0.1 m³. Area x height differs from them in the
#: 16th digit (891.0000000000001); the supplement's tables were built with the rounded
#: values, and the two agree to the printed precision.
VOLUMES = {room: round(ROOM_DESIGN[room].volume_m3, 1) for room in ROOMS}
ROOM_LABELS = ROOM_NAMES
WORK_START, WORK_END, STEP_MIN = WH_START, WH_END, TIMESTEP
BLOCK_DAYS = 20
BOOTSTRAP_DRAWS = 5000
PCT, AIR, EXC = "pct_time_above_limit", "air_vol_m3", "exceedance_ppm_min"
BASELINE, ORACLE = "pid_derived", "pid_per_room"
LABELS = {**{key: arm.label for key, arm in arms.ARMS.items()}, **arms.VARIANT_LABELS}
ARM_ORDER = list(arms.SUPPLEMENT_ORDER)
CELLS = {key: cell.table_label for key, cell in arms.ABLATION_CELLS.items()}
ASCII = {"—": "--", "–": "-", "·": ".", "₂": "2", "³": "3", "∫": "integral ", "⚠": "(!)", "≥": ">=",
         "≤": "<=", "→": "->", "×": "x", "’": "'", "“": '"', "”": '"', "…": "...", "−": "-", "️": ""}


def score(directory: Path, prefix: str) -> pd.DataFrame:
    """Per room and day: time above the limit [%], outdoor air [m3], exceedance [ppm min]."""
    frames = []
    for kind in ("co2", "actions"):
        frame = pd.read_csv(directory / f"{prefix}_{kind}.csv").set_index(["room", "day"])
        frame.columns = [int(float(c)) for c in frame.columns]
        frames.append(frame[[c for c in frame.columns if WORK_START <= c <= WORK_END]])
    co2, actions = frames
    volume = actions.index.get_level_values("room").map(VOLUMES).to_numpy()
    return pd.DataFrame({PCT: (co2 > CO2_SCORING_LIMIT).mean(axis=1) * 100,
                         AIR: actions.sum(axis=1) * STEP_MIN / 60 * volume,
                         EXC: (co2 - CO2_SCORING_LIMIT).clip(lower=0).sum(axis=1) * STEP_MIN})


def pooled(directories: list[Path], prefix: str) -> pd.DataFrame:
    """Replicated runs as one arm: the mean per room and day."""
    return pd.concat([score(d, prefix) for d in directories]).groupby(["room", "day"]).mean()


def paired_p(diff: pd.Series) -> float:
    """Wilcoxon signed-rank p of paired differences; 1 when they are all zero."""
    diff = diff.round(9)
    return 1.0 if (diff == 0).all() else float(wilcoxon(diff).pvalue)


def fmt_p(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def signed(value: float, digits: int = 2) -> str:
    return f"${'+' if value >= 0 else '-'}${abs(value):.{digits}f}"


def tabular(columns: str, header: list[str], rows: list[list[str]]) -> str:
    """A LaTeX tabular with one header line."""
    body = "\n".join(" & ".join(row) + r" \\" for row in rows)
    return (f"\\begin{{tabular}}{{{columns}}}\n\\hline\n" + " & ".join(header) + " \\\\ \\hline\n"
            + body + "\n\\hline\n\\end{tabular}\n")


def write(name: str, text: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(text)
    LOG.info("wrote %s (%d lines)", name, text.count("\n"))


def write_verbatim(name: str, text: str) -> None:
    """A prompt or schema as an ASCII listing; fails on a character without a transliteration."""
    for char, plain in ASCII.items():
        text = text.replace(char, plain)
    stray = sorted({c for c in text if ord(c) > 127})
    if stray:
        raise ValueError(f"{name}: no ASCII transliteration for {stray}")
    write(name, text.rstrip() + "\n")


# ── S1: prompts and schemas ──────────────────────────────────────────────────
def json_schema(model: type) -> str:
    """A reply schema as the JSON schema the server enforces, without the class docstring."""
    schema = model.model_json_schema()
    schema.pop("description", None)
    for nested in schema.get("$defs", {}).values():
        nested.pop("description", None)
    return f"{model.__name__}\n{json.dumps(schema, indent=1, ensure_ascii=False)}"


def prompts_and_schemas() -> None:
    targets = {"co2_target": CO2_OPERATING_TARGET, "co2_limit": CO2_SCORING_LIMIT}
    rule = "\n\n----- user message -----\n"
    write_verbatim("prompt_stateful.txt", prompts.control_system_prompt() + rule
                   + prompts.PHASE2_USER_TEMPLATE_WITH_TREND)
    write_verbatim("prompt_loop_controller.txt", prompts.PHASE6_SYSTEM_PROMPT.format(**targets) + "\n"
                   + prompts.PHASE6_LESSON_HEADER + prompts.PHASE6_LESSON_TEMPLATE + rule
                   + prompts.PHASE2_USER_TEMPLATE_WITH_TREND)
    write_verbatim("prompt_loop_reflector.txt", prompts.PHASE6_REFLECT_SYSTEM_PROMPT + rule
                   + prompts.PHASE6_REFLECT_USER_TEMPLATE)
    write_verbatim("prompt_ablation.txt", "===== reflector, full findings and verdict only =====\n"
                   + prompts.reflect_system_prompt(frozenset())
                   + "\n===== reflector without evaluator, nobody detecting =====\n"
                   + prompts.PHASE6_REFLECT_PURE_SYSTEM_PROMPT + rule + prompts.PHASE6_REFLECT_PURE_USER_TEMPLATE)
    first_call = json.loads((RESULTS / "llm_tuner" / "tuning_log.jsonl").read_text().splitlines()[0])
    write_verbatim("prompt_tuner.txt", pid_tuner._SYSTEM_PROMPT + rule + first_call["prompt_user"])
    meta_system = prompts.PHASE7_STRATEGY_SYSTEM_PROMPT.format(
        **targets, band_low=CO2_OPERATING_TARGET - strategist._BAND_LOW_MARGIN,
        band_high=CO2_OPERATING_TARGET - strategist._BAND_HIGH_MARGIN,
        hard_react=CO2_OPERATING_TARGET + strategist._HARD_REACT_MARGIN,
        tolerate_pct=strategist._TOLERATE_PCT_ABOVE, room_id="{room_id}",
        waste_clause=strategist._WASTE_CLAUSE.format(trigger=strategist.WASTE_TRIGGER_PCT,
                                                     co2=CO2_OPERATING_TARGET - strategist.WASTE_MARGIN))
    write_verbatim("prompt_meta.txt", meta_system + rule + prompts.PHASE7_STRATEGY_USER_TEMPLATE)
    models = (schemas.ControlOutput, schemas.Lesson, schemas.LessonList, schemas.PIDTuningResult,
              schemas.VentRule, schemas.VentilationStrategy)
    write_verbatim("schemas.txt", "\n\n".join(json_schema(model) for model in models))


def lesson_examples() -> None:
    """Lessons as stored: the reported LLM-Loop after day 99, and variant (v) with the inverted direction."""
    for name, path in (("lessons_loop_room9.txt", RESULTS / "llm_lessons" / "lessons_room9.md"),
                       ("lessons_nodetector_qwen_room9.txt",
                        RESULTS / "reflection_test" / "qwen3.5-9b" / "nobody_detects_window1" / "lessons_room9.md")):
        write_verbatim(name, re.sub(r" *<!--.*?-->", "", path.read_text()))


# ── S2: controller settings ──────────────────────────────────────────────────
def gain_tables() -> None:
    from simventurebench.runners.pid_per_room import CROSSFIT_PICKS, HALVES  # lazy: heavy imports
    picks = pd.read_csv(CROSSFIT_PICKS).set_index(["picked_on", "room"])
    halves = [label for label, _, _ in HALVES]
    tuned = pd.read_csv(RESULTS / "llm_tuner" / "param_history.csv")
    final = tuned[tuned.day == tuned.day.max()].set_index("room")
    seed_kp, seed_tau = pid_tuner._SEED_KP_MAGNITUDE, pid_tuner._SEED_TAU_I_MIN
    gains = lambda pick: (f"{pick.kp_magnitude:.4f} / {pick.tau_i_min:.0f}"
                          + (" (with derivative)" if pick.kd_mode == "kd_ratio" else ""))
    rows = [[ROOM_LABELS[r], f"{seed_kp:.4f} / {seed_tau:.0f}", *[gains(picks.loc[(half, r)]) for half in halves],
             f"{final.loc[r, 'kp_magnitude']:.4f} / {final.loc[r, 'tau_i_min']:.0f}"] for r in VOLUMES]
    write("tab_gains.tex", tabular("lllll", ["Room", "PID-Derived",
          *[f"PID-PerRoom, selected on days {half.replace('-', '--')}" for half in halves],
          "LLM-Tuner, day 99"], rows))


def rl_table(baseline: pd.DataFrame) -> None:
    replicates = pd.read_csv(RESULTS / "main_table_daily_replicates.csv")
    policies = replicates[replicates.run.str.startswith("rl_ppo_policy")].groupby("run")[[PCT, AIR]].mean()
    policies = policies.sort_values(AIR)
    rows = [[run.replace("rl_ppo_policy", ""), f"{row[PCT]:.3f}", f"{row[AIR]:.0f}",
             signed((row[AIR] / baseline[AIR].mean() - 1) * 100, 1)] for run, row in policies.iterrows()]
    write("tab_rl_policies.tex", tabular("rrrr", ["Training seed", r"Time above limit [\%]",
          "Outdoor air [m$^3$]", r"Air against PID-Derived [\%]"], rows))


# ── S3: full results ─────────────────────────────────────────────────────────
def bootstrap_interval(diff: pd.Series) -> tuple[float, float]:
    """95 % interval of the mean of daily differences, resampling days."""
    rng = np.random.default_rng(0)
    values = diff.to_numpy()
    means = values[rng.integers(0, len(values), size=(BOOTSTRAP_DRAWS, len(values)))].mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def tests_table(daily: pd.DataFrame) -> None:
    """Three views of each arm's gap to PID-Derived, and its difference in outdoor air."""
    wide = {kpi: daily.pivot_table(index=["room", "day"], columns="run", values=kpi) for kpi in (PCT, AIR)}
    arms = [a for a in ARM_ORDER if a != BASELINE] + [ORACLE]
    rows, room_day, by_day = [], [], []
    for arm in arms:
        meeting = (wide[PCT][arm] - wide[PCT][BASELINE]).loc[MEETING_ROOMS]
        room_day.append((meeting.mean(), paired_p(meeting)))
        daily_gap = meeting.groupby("day").mean()
        by_day.append((daily_gap.mean(), paired_p(daily_gap)))
    for arm, (gap, _), p_room, (gap_day, _), p_day in zip(
            arms, room_day, holm([p for _, p in room_day]), by_day, holm([p for _, p in by_day])):
        all_rooms = wide[PCT][arm] - wide[PCT][BASELINE]
        air = (wide[AIR][arm] - wide[AIR][BASELINE]).groupby("day").mean()
        low, high = bootstrap_interval(air)
        rows.append([LABELS[arm], signed(gap), fmt_p(p_room), signed(gap_day), fmt_p(p_day),
                     signed(all_rooms.mean()), fmt_p(paired_p(all_rooms)),
                     f"{signed(air.mean(), 0)} [{signed(low, 0)}, {signed(high, 0)}]"])
    write("tab_tests.tex", tabular("lrrrrrrr", ["Arm", r"$\Delta$ room-days", r"$p_\mathrm{Holm}$",
          r"$\Delta$ days", r"$p_\mathrm{Holm}$", r"$\Delta$ four rooms", "$p$",
          "Outdoor air [m$^3$], 95\\,\\% interval"], rows))


# ── S4: reflection loop ──────────────────────────────────────────────────────
def ablation_tables() -> None:
    from simventurebench.analysis.figures import MODEL_LABELS  # lazy: the figure module is heavy
    daily = pd.read_csv(RESULTS / "reflection_test" / "daily_kpis.csv")
    daily[["model", "cell", "window"]] = daily.run.str.split("|", expand=True)
    rows = []
    for model in ("ministral-8b", "qwen3.5-9b"):
        runs = daily[daily.model == model]
        windows = runs.groupby(["cell", "window"])[PCT].mean().unstack()
        meeting = runs[runs.room.isin(MEETING_ROOMS)].pivot_table(index=["room", "day", "window"],
                                                                 columns="cell", values=PCT)
        for cell in arms.REPORTED_CELLS:
            rows.append([MODEL_LABELS[model], CELLS[cell], f"{windows.loc[cell].mean():.1f} $\\pm$ {windows.loc[cell].std():.1f}",
                         " / ".join(f"{v:.1f}" for v in windows.loc[cell]),
                         f"{meeting[cell].mean():.1f}", f"{runs[runs.cell == cell][AIR].mean():.0f}"])
    write("tab_ablation.tex", tabular("llrrrr", ["Model", "Variant", r"Time above limit [\%]",
          "By window", r"Meeting rooms [\%]", "Outdoor air [m$^3$]"], rows))


def meta_rule_tables() -> None:
    """LLM-Rules' default table and the table of each room after the last night."""
    def render(rules: list[dict]) -> str:
        return "; ".join(f"up to {r['co2_ceiling']:.0f} ppm: {r['ach']:.2f} ACH" for r in rules)

    default = _default_strategy(1)
    text = "Default table, all rooms, day 0\n  " + render([r.model_dump() for r in default.rules]) + "\n"
    log = [json.loads(line) for line in (RESULTS / "llm_rules" / "strategy_log.jsonl").read_text().splitlines()]
    last_day = max(entry["day"] for entry in log)
    for entry in sorted((e for e in log if e["day"] == last_day), key=lambda e: e["room"]):
        text += f"\n{ROOM_LABELS[entry['room']]}, after night {last_day}\n  base: {render(entry['rules'])}\n"
        for period, rules in entry.get("time_overrides", {}).items():
            text += f"  {period}: {render(rules)}\n"
    write_verbatim("meta_rule_tables.txt", text)


# ── S5–S7: further day sets, controls, noise and repeats ──
def parked_tables() -> None:
    """Tables of the further day sets and controls, from the same functions as ``src/simventurebench/analysis/day_sets.py``."""
    import simventurebench.analysis.day_sets as parked  # lazy: that module imports this one
    rows = []
    arms = (("LLM-Tuner", "llm_tuner", "v1 v2 v3 v4 v5"), ("LLM-Rules", "llm_rules", "v1 v2 v3 v4 v5"),
            ("LLM-Lessons", "llm_lessons", "v1 v2"), ("PID-PerRoom", None, "v1 v2 v3 v4 v5"))
    for label, arm, sets in arms:
        for name in sets.split():
            suffix = parked.DAY_SETS[name]
            base = score(RESULTS / f"pid_derived{suffix}", "pid_derived")
            if arm is None:
                run = parked.per_room_pid(suffix)
            else:
                directory, prefix = parked.ARMS[arm]
                run = score(RESULTS / (directory + suffix), prefix)
            g = parked.gap_row(run, base)
            pid_air = base[AIR].loc[run.index].mean()
            rows.append([label, name, f"{g['pct']:.3f}",
                         f"{base[PCT].loc[run.index].mean():.3f}", f"{signed(g['gap_all'], 3)} ({fmt_p(g['p_all'])})",
                         f"{signed(g['gap_meet'], 3)} ({fmt_p(g['p_roomday'])})",
                         f"{signed(g['d_air'] / pid_air * 100, 1)} [{signed(g['air_lo'], 0)}, {signed(g['air_hi'], 0)}]"])
    write("tab_day_sets.tex", tabular("llrrrrr", ["Arm", "Days", r"Above limit [\%]", r"PID-Derived [\%]",
          r"$\Delta$ all rooms ($p$)", r"$\Delta$ meeting rooms ($p$)", r"$\Delta$ air [\%] [m$^3$ interval]"], rows))

    rows = []
    for sigma in (0,) + parked.NOISE_LEVELS:
        tag = f"_noise{sigma}" if sigma else ""
        tuner = score(RESULTS / f"llm_tuner{tag}", "llm_tuner")
        pid = score(RESULTS / f"pid_derived{tag}", "pid_derived")
        g = parked.gap_row(tuner, pid)
        history = pd.read_csv(RESULTS / f"llm_tuner{tag}" / "param_history.csv")
        called = history[history.room.isin(MEETING_ROOMS)].groupby("room").llm_called.sum()
        rows.append([str(sigma), f"{g['pct']:.2f}", f"{pid[PCT].mean():.2f}", f"{signed(g['gap_meet'])} ({fmt_p(g['p_roomday'])})",
                     signed(g["d_air"] / pid[AIR].mean() * 100, 1), " / ".join(str(int(called[r])) for r in MEETING_ROOMS)])
    write("tab_tuner_noise.tex", tabular("rrrrrr", ["Noise [ppm]", r"Tuner above limit [\%]", r"PID-Derived [\%]",
          r"$\Delta$ meeting rooms ($p$)", r"$\Delta$ air [\%]", "Nights tuned, meeting rooms"], rows))

    rows = []
    for name in ("llm_rules", "llm_rules_repeat2", "llm_rules_repeat3"):
        run = score(RESULTS / name, "llm_rules")
        rows.append([{"llm_rules": "Run of record", "llm_rules_repeat2": "Repeat 1", "llm_rules_repeat3": "Repeat 2"}[name],
                     f"{run[PCT].mean():.3f}", f"{run[AIR].mean():.1f}"])
    write("tab_meta_repeats.tex", tabular("lrr", ["LLM-Rules, protocol days", r"Above limit [\%]", "Outdoor air [m$^3$]"], rows))


def review_controls_tables() -> None:
    """Tables of the validation probe and the no-LLM controls (``src/simventurebench/analysis/controls.py``)."""
    import simventurebench.analysis.controls as rc  # lazy: that module imports this one
    sets = rc.DAY_SETS
    common = {n: rc.pid_at(int(CO2_OPERATING_TARGET), s) for n, s in sets.items()}
    to_common = rc.over_sets(rc.TUNER, rc.TUNER_PREFIX, common)

    llm = {n: score(RESULTS / f"{rc.TUNER}{s}", rc.TUNER_PREFIX) for n, s in sets.items()}
    noisy = lambda name: [f"{score(RESULTS / f'{name}_noise{s}', rc.TUNER_PREFIX)[PCT].mean():.2f}" for s in rc.NOISE_LEVELS]
    rows = [["LLM-Tuner"] + [f"{llm[n][PCT].mean():.2f}" for n in sets]
            + [f"{to_common.loc['pooled', 'run_pct']:.2f}", "--"] + noisy(rc.TUNER)]
    for variant in rc.RULE_VARIANTS:
        g = rc.over_sets(f"llm_tuner_rules_as_code_{variant}", rc.TUNER_PREFIX, llm)
        rows.append([f"Coded rules, {variant}"] + [f"{g.loc[n, 'run_pct']:.2f}" for n in sets]
                    + [f"{g.loc['pooled', 'run_pct']:.2f}", f"{signed(g.loc['pooled', 'd_air'], 0)} ({fmt_p(g.loc['pooled', 'p_air'])})"]
                    + noisy(f"llm_tuner_rules_as_code_{variant}"))
    write("tab_rule_tuner.tex", tabular("l" + "r" * 10, ["Run"] + list(sets) + ["Pooled", "Air against tuner [m$^3$] ($p$)"]
          + [f"Noise {s} ppm" for s in rc.NOISE_LEVELS], rows))

    calls = []
    for suffix in sets.values():
        history = pd.read_csv(RESULTS / f"{rc.TUNER}{suffix}" / "param_history.csv")
        for _, room in history.groupby("room"):
            room = room.sort_values("day").reset_index(drop=True)
            for i, row in room[room["llm_called"]].iterrows():
                before = room["kp_magnitude"].iloc[i - 1] if i else rc._SEED_KP_MAGNITUDE
                earlier = list(room["max_co2_ppm"].iloc[max(0, i - rc.RULE_STREAK):i][::-1])
                calls.append((rc.situation(row["max_co2_ppm"], earlier).split(",")[0], rc.move(row["kp_magnitude"], before)))
    counts = pd.crosstab(*zip(*calls)).reindex(columns=["lower", "same", "raise"], fill_value=0)
    labels = {"breach": "Breach (rule 1: raise)", "between: rules say hold": "Maximum between 950 and 1215 ppm (rule 2: hold)",
              "well below target": "Maximum below 950 ppm (rule 2: ease)"}
    rows = [[labels[s]] + [str(int(v)) for v in counts.loc[s]] + [str(int(counts.loc[s].sum()))] for s in labels]
    write("tab_tuner_decisions.tex", tabular("lrrrr", ["Day of the call", "Gain lowered", "Unchanged", "Gain raised", "Calls"], rows))



def review_probe_tables() -> None:
    """The validation of the CO2 plant (Aalto office and Aalborg offices)."""
    aalto = json.loads((RESULTS / "validation_aalto" / "summary.json").read_text())
    aalborg = json.loads((RESULTS / "validation_aalborg" / "summary.json").read_text())
    aalto_fit, aalborg_fit = aalto["fitted"]["corrected"], aalborg["fitted"]

    def validation_row(label: str, stats: dict, step_min: int) -> list[str]:
        share = stats["bias_occupied"] / stats["mean_excess_occupied"] * 100
        hours = stats.get("minutes", stats.get("samples")) * step_min / 60
        return [label, f"{hours:,.0f}", f"{stats['rmse_all']:.0f}", f"{stats['rmse_occupied']:.0f}",
                f"{signed(stats['bias_occupied'], 0)} ({signed(share, 0)}\\,\\%)"]

    infiltration = "infiltration {:.2f}\\,h$^{{-1}}$ fitted on {}"
    rows = [validation_row("Laboratory office, nothing fitted", aalto["fixed"]["corrected/default"]["pooled"], 1),
            validation_row("Laboratory office, background from the supply air",
                           aalto["fixed"]["corrected/supply_air"]["pooled"], 1),
            validation_row("Laboratory office, " + infiltration.format(aalto_fit["natural_ach"], "one file, other two"),
                           aalto_fit["test"]["pooled"], 1),
            validation_row("Six offices, nothing fitted", aalborg["primary"]["pooled"], aalborg["step_min"]),
            validation_row("Six offices, background per room from unoccupied samples",
                           aalborg["secondary_empirical_background"]["pooled"], aalborg["step_min"]),
            validation_row("Six offices, " + infiltration.format(aalborg_fit["natural_ach"], "February to June, July on"),
                           aalborg_fit["test"]["pooled"], aalborg["step_min"])]
    write("tab_validation.tex", tabular("lrrrr", ["Dataset and setting", "Hours", "RMSE, all [ppm]",
                                                  "RMSE, occupied [ppm]", "Bias, occupied [ppm] (of excess)"], rows))
    rooms = [[room, f"{aalborg['volumes_m3'][room]:.1f}"] + validation_row("", aalborg["primary"][room],
                                                                           aalborg["step_min"])[1:]
             for room in aalborg["volumes_m3"]]
    write("tab_validation_rooms.tex", tabular("lrrrrr", ["Office", "Volume [m$^3$]", "Hours", "RMSE, all [ppm]",
                                                         "RMSE, occupied [ppm]", "Bias, occupied [ppm] (of excess)"], rooms))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    daily = pd.read_csv(RESULTS / "main_table_daily.csv")
    baseline = score(RESULTS / "pid_derived", "pid_derived")
    prompts_and_schemas()
    lesson_examples()
    gain_tables()
    rl_table(baseline)
    tests_table(daily)
    ablation_tables()
    meta_rule_tables()
    parked_tables()
    review_controls_tables()
    review_probe_tables()


if __name__ == "__main__":
    main()
