# Data format

`simventurebench fetch-data` extracts the deposit into `results/`; new runs are written there
too. The deposit has 1,272 files in 242 run folders and inputs, packed as 10 zip archives, one per family
of `runs_manifest.csv`.

## A run folder

Every run writes three CSV files with the same layout, prefixed with the arm's tag:

| File | Values |
|---|---|
| `<tag>_co2.csv` | CO₂ concentration of the room at the end of each 10-min step [ppm] |
| `<tag>_actions.csv` | mechanical ventilation rate during the step [ACH], infiltration excluded |
| `<tag>_people.csv` | occupants in the room |

Rows are `room, day`; the columns `10`, `20`, … `1440` are the minute of the day at the end of
each step. `analysis.runs.load_run(folder, prefix="<tag>_")` reads a folder back, and
`analysis.kpi.compute_kpis` scores it ([protocol.md](protocol.md#metrics)). Most runs hold the
four scored rooms (1, 6, 9, 14); the PID gain grid (`pid_gain_grid*/`) holds all 14 rooms of
the floor, so keep only those four before comparing it with a run of record.

The language-model runs add their records:

| File | Arm | Contents |
|---|---|---|
| `<tag>_interactions.jsonl` | LLM-Step, LLM-Lessons | one line per control call: room, day, minute, the prompt, the rate proposed and the rate applied, success, call metrics |
| `lessons_room<N>.md`, `lesson_history.jsonl`, `nightly_calls.json` | LLM-Lessons | the lesson store of each room at the end, its history night by night, the nightly calls |
| `param_history.csv`, `tuning_log.jsonl` | LLM-Tuner | the PID gains of each room and night; each tuning call |
| `strategy_log.jsonl` | LLM-Rules | each nightly revision of the rule table, with its stated reason |

## Folder names

The folder of a classical or RL run is `<arm>` followed by a suffix for every
setting that differs from the protocol's, in this order:

| Suffix | Setting | Option of `simventurebench run` |
|---|---|---|
| `_target<ppm>` | operating target | `--co2-target` |
| `_noise<σ>` | sensor noise [ppm] | `--sensor-sigma` |
| `_db<ppm>` | dead band of PID-Derived | `--pid-dead-band` |
| `_fr<x>`, `_ach<x>` | fixed-rate scale, constant rate | `--fixed-rate-scale`, `--fixed-rate-ach` |
| `_steps<n>` | DCV steps | `--dcv-steps` |
| `_kp<x>`, `_taui<min>` | PID gains | `--pid-kp`, `--pid-tau-i` |
| `_limit_override` | PID-Derived with LLM-Rules' coded rule: the maximum rate at or above the limit | `--limit-override` |
| `_gen<L/h>`, `_out<ppm>`, `_ctlout<ppm>` | plant generation rate, plant outdoor CO₂, the controller's assumed outdoor CO₂ | `--plant-generation-lh`, `--plant-outdoor`, `--controller-outdoor` |
| `_rho<x>`, `_N<n>`, `_realised_occupancy` | MPC penalty, horizon, true occupancy | `--mpc-rho`, `--mpc-horizon`, `--mpc-true-occupancy` |
| `_stress-<profile>` | stress profile, under `stress_profiles/` | `--stress-profile` |
| `_policy<k>` | RL policy | `--rl-model results/rl_policies/policy<k>/model.zip` |
| `_dayset2` … `_dayset5` | day set | `--day-set` |

The language-model runs keep the names of their runs of record (`llm_rules`,
`llm_tuner`, …), with the same `_daysetN` and `_noise<σ>` suffixes, and `_repeat2`,
`_repeat3` for repeats. `runs_manifest.csv` names every folder explicitly.

## The manifest of runs

`src/simventurebench/runs_manifest.csv`, one row per deposited folder:

| Column | Meaning |
|---|---|
| `folder` | path under `results/` |
| `former_folder` | the folder's name before it took the paper's names; metadata and records may use it |
| `family` | the archive it is packed in, and the `--family` of `rerun` |
| `tier` | 0: an input; 1: CPU, repeats exactly; 2: local language model |
| `repeats_exactly` | whether a re-run gives the same bytes |
| `command` | the `simventurebench` command that made it |
| `provider`, `model`, `quantisation`, `prompt_version`, `workers`, `temperature` | the serving of a language-model run |
| `seed_list`, `operating_target_ppm` | the days and the target |
| `elapsed_s` | wall time of the run of record |
| `note` | anything else a re-run needs to know |

## Checksums

- `results/MANIFEST.sha256` holds the SHA-256 of every deposited file; `simventurebench verify
  --runs` checks the run tree against it. JSON files are hashed in a canonical form without the
  fields that record when, where or from which commit they were written (`code_version`,
  `commit`, `run_dir`, `date`, `created`, `generated`, `timestamp`, `elapsed_s`, `steps_per_s`).
- `src/simventurebench/deposit_archives.sha256` holds the SHA-256 of each archive;
  `fetch-data` checks every download against it before using it.
- `src/simventurebench/expected_outputs.sha256` holds those of the 55 tables, figures, listings
  and reports that `reproduce` rebuilds; `simventurebench verify` checks them.

## Provenance fields

Commit hashes and `code_version` strings in the run metadata refer to the development repository
in which the runs were made; they identify a code state but cannot be checked out here. Paths in
the metadata were mapped to this repository's layout when the deposit was built.
The run folders and files carry the paper's names, but metadata and language-model records
(prompts, lessons, logs) were left as written, so they may name a folder by its former name;
the `former_folder` column of `runs_manifest.csv` maps the two.

The ten RL policy files (`rl_policies/policy<k>/model.zip`, and the package's copies in
`src/simventurebench/data/rl_policies/`) were saved without two training settings that
stable-baselines3 stores as Python code, `clip_range` and `lr_schedule`: that code carried the
training machine's file paths, and only the Python version that saved it can restore it.
Loading takes PPO's defaults for both, which are the values of the training (0.2 and 3e-4).
The policy weights are those the training wrote.
