# Reproducing the paper

Install the locked versions and fetch the data as in the [README](../README.md#reproducing-the-paper). All commands run from the
repository root, or from anywhere with `SVB_HOME` set to it. `SVB_RESULTS` and `SVB_OUTPUTS`
move the run tree and the rebuilt outputs elsewhere (`src/simventurebench/paths.py`).

The work falls into three tiers by what it needs and how exactly it repeats.

## Tier 0: tables, figures and reports (CPU, ~30 s, byte for byte)

```bash
simventurebench reproduce     # rebuilds everything below
simventurebench verify        # checks the 55 outputs against expected_outputs.sha256
```

`reproduce` runs 7 steps in dependency order: the main table and the reflection test's scorer
write their tables into `results/`, then the figures and the supplement read them. Each step's printed report is saved as
`outputs/reports/<step>.txt`; the reports hold the paired tests and checks that the paper quotes
but does not tabulate (for example `day_sets.txt`, `controls.txt`, `energy.txt`). They name the
arms by their keys (`simventurebench list`) or by the names the paper prints. `reproduce`
writes the reports with the project's paths made relative and without Python warnings, which
name local files, so `verify` compares them like the tables. Values the text quotes for one room and day (the day of
Fig. 2, for example) are rows of `results/main_table_daily.csv`, one per arm, room and day.

`verify` compares figures by their bytes too, but a figure that differs only fails the check with
`--strict`, as its bytes depend on the matplotlib version. Every table, CSV and text output must
match exactly.

### Main paper

| Item | Output | Made by |
|---|---|---|
| Fig. 1, the benchmark and the four placements | drawn by hand; its colours from `outputs/figures/arm_colours.tex` | `figures` |
| Table 1, the arms; Table 2, the rooms | written in the paper | — |
| Fig. 2, one day in the small meeting room | `outputs/figures/fig2_day_room6.pdf` | `figures` |
| Table 3, main results | `outputs/figures/table_main_text.tex` (all columns: `table1_main.csv`, `.tex`) | `main_table`, `figures` |
| Fig. 3, time above the limit against outdoor air | `outputs/figures/fig1_pareto.pdf` | `figures` |
| Table 4, a rule table of LLM-Rules | `outputs/figures/table_rules_example.tex` | `figures` |
| Fig. 4, estimated energy by term | `outputs/figures/fig_energy_main.pdf` | `figures` |
| Fig. 5, where the arms differ, by room | `outputs/figures/fig4_rooms.pdf` | `figures` |
| Fig. 6, time above the limit over the 100 days | `outputs/figures/figA_learning_curve.pdf` | `figures` |
| Table 5, every arm on five day sets | `outputs/figures/table_day_sets.tex` (also `reports/day_sets.txt`, section 8) | `figures` |
| Table 6, sensor noise | `outputs/figures/table_noise.tex` | `figures` |
| Table 7, guidelines by placement | written in the paper | — |
| Graphical abstract, its two CO₂ insets | drawn by hand; the traces from `outputs/figures/ga_day_trace.csv` | `figures` |

Every figure draws each arm in the style that `src/simventurebench/arms.py` gives it, so an arm
has one colour, marker and line style throughout.

### Supplementary Material

The prompts, output schemas, example lessons and rule tables of S1 are
`outputs/supplement/prompt_*.txt`, `schemas.txt`, `lessons_*.txt` and `meta_rule_tables.txt`.

| Item | Output | Item | Output |
|---|---|---|---|
| Table S1 | `tab_validation.tex` | Table S6 | `tab_day_sets.tex` |
| Table S2 | `tab_validation_rooms.tex` | Table S7 | `tab_tuner_decisions.tex` |
| Fig. S1 | `figures/figC_pi_landscape.pdf` | Table S8 | `tab_rule_tuner.tex` |
| Table S3 | `tab_gains.tex` | Table S9 | `tab_tuner_noise.tex` |
| Fig. S2 | `figures/figF_rl_training.pdf` | Fig. S3 | `figures/figB_reflector_ablation.pdf` |
| Table S4 | `tab_rl_policies.tex` | Table S10 | `tab_ablation.tex` |
| Table S5 | `tab_tests.tex` | Table S11 | `tab_meta_repeats.tex` |

Tables are in `outputs/supplement/`, figures in `outputs/figures/`; all are written by the
`supplement` and `figures` steps (Fig. S3, the reflection test, also needs `score_ablation`).

## Tier 1: deterministic runs (CPU, ~45 min, byte for byte)

A full re-run of Tier 1 took 43 min on an Apple M5 and found every
deposited file identical.

Every run that needs no language model repeats exactly. `rerun` re-runs deposited folders with
the commands of `runs_manifest.csv`, and `verify --runs` compares the run tree with the deposit's
checksums (`results/MANIFEST.sha256`). All of Tier 1 is `rerun --tier 1`; its two validation
runs need the measured datasets first, `simventurebench fetch-data --validation`. One family:

```bash
simventurebench rerun --tier 1 --family classical --dry-run   # list the commands
simventurebench rerun --tier 1 --family classical
simventurebench verify --runs
```

| Family | Runs | What | Runtime (Apple M5) |
|---|---|---|---|
| `classical` | 85 | the classical arms and their sweeps: targets (for PID-Derived also the fine steps of 5 ppm), sensor noise, fixed-rate scales, day sets; PID-Derived with LLM-Rules' limit override; MPC-Forecast with the realised occupancy | ~10 s per arm and 100 days; MPC ~70 s |
| `rl` | 80 | the ten RL policies, evaluated on the protocol, sensor noise and day sets | ~15 s each |
| `control` | 24 | a control without a language model: LLM-Tuner with the rules of its prompt as code, in three variants, on the five day sets and under sensor noise | minutes |
| `pid_gains` | 6 | the SIMC gains, the 70-point gain grid and the per-room selection, and the grid on the four further day sets | ~6 min with 8 processes |
| `validation` | 2 | the plant against the Aalto and Aalborg datasets; first `simventurebench fetch-data --validation` | ~1 min |

`rerun --match TEXT` selects folders by name, for example `--match _dayset2`. A re-run of a
run of record overwrites it; the deposit can always be fetched again (`fetch-data --force`).

**Retraining the RL policies** is the one Tier 1 run that `rerun` skips. It gives the same
policy weights, optimiser state and episode rewards as the deposited policies (checked for
seed 1), but the policy archive and the training logs also store clock times and pickled code,
so their bytes differ. `train-rl` will not overwrite a policy; retrain into a new folder, ~7 min
per policy:

```bash
simventurebench run train-rl --seed 1 --out results/rl_policies_retrained/policy1
```

## Tier 2: language-model runs

The 42 local runs need LM Studio serving the pinned model files. Set-up, model files, and hosted
providers for new runs are in [llm-serving.md](llm-serving.md).

A language-model run does not repeat exactly: the same prompt can give a different decision at a
near-tie, and the adaptive arms amplify it. The deposited runs are the record; a re-run is
compared with them statistically. LLM-Tuner is the exception: served serially, it repeated its
run of record byte for byte twice.

The LLM runners refuse to overwrite a saved run unless given `--overwrite`. To re-run one, give
it a new folder, and compare:

```bash
simventurebench rerun --tier 2 --dry-run                      # the commands of every run of record
simventurebench run llm_tuner --output-dir results/llm_tuner_rerun
simventurebench run llm_rules --day-set v2 --output-dir results/llm_rules_dayset2_rerun
```

Runtimes as recorded for the runs of record, on an Apple M5:

| Runs | Command | Runtime |
|---|---|---|
| LLM-Step | `run llm_step` | 3.1 h (22,000 calls, 4 workers) |
| LLM-Lessons (v6) | `run llm_lessons` | 3.7 h (22,000 calls and 400 nightly reflections, 4 workers) |
| LLM-Tuner | `run llm_tuner` | 7 min (82 nightly calls, serial) |
| LLM-Rules (v7) | `run llm_rules` | 58 min (400 nightly calls, 4 workers) |
| The reflection test, 18 runs of 10 days | `run reflection-test --model M --cell C --day-offset D` | 8.2 h in all |

`--day-set v2` … `v5` runs an arm on one of the four further sets of 100 days; its default folder
then carries the suffix of the record (`_dayset2` …).
