# SimVentureBench

A benchmark for CO₂-based ventilation control. Your controller sets the mechanical ventilation
of an office room every 10 min, in air changes per hour (ACH), from a CO₂ reading. It is told an operating target of 1000 ppm
and scored against a limit of 1215 ppm. Two numbers score it, and lower is better for both: the
time the room spends above the limit, and the outdoor air the ventilation brings in, which sets
the energy. The two trade off.

SimVentureBench runs your controller in four rooms of a simulated 14-room office over 100 days and
scores it beside the paper's eight baselines and a reference that knows the head count. Every
controller faces the very same occupants on every day, so the differences come from the
controllers alone. Bring your own controller, whatever the method, and see
[where it lands](#where-does-your-controller-land) beside the paper's PID, MPC, reinforcement
learning and language-model controllers. It is also the code and data of the paper

> J. L. Bruse, J. P. Giraldo Pérez, J. Odriozola González. *Where does a small LLM fit in
> CO₂-based ventilation control? A benchmark against established controllers.* Submitted to
> Energy and Buildings, 2026.

and rebuilds everything the paper reports.

## Install

Python 3.10 or later (tested on 3.10–3.14), in a fresh virtual environment
(`python -m venv .venv`; with uv, `uv venv`, then `uv pip install` in place of `pip install`):

```bash
git clone https://github.com/Vicomtech/SimVentureBench.git && cd SimVentureBench
pip install .              # the core: the simulator, the protocol, compare, most baselines
pip install ".[mpc,rl]"    # MPC-Forecast and RL-PPO too
```

| Install group | Adds | For |
|---|---|---|
| core | simpy, numpy, pandas, scipy, jsonschema, tqdm | your controllers, the baselines but the two below, `compare` |
| `mpc` | do-mpc, CasADi | MPC-Forecast |
| `rl` | torch, stable-baselines3, gymnasium | RL-PPO, policies from any RL library, the training environment |
| `llm` | agno, openai, anthropic, httpx, pydantic, python-dotenv | the language-model arms |
| `paper` | matplotlib, seaborn, statsmodels | the paper's figures and tables |
| `all` | all of the above | reproducing the paper |

## Score your controller

A controller has an `act` method that turns a CO₂ reading into a ventilation rate, every 10 min
of the working day:

```python
import simventurebench as svb

class OnOff:
    def __init__(self, room):          # room: id, name, volume, design occupancy, target
        self.on = False

    def reset(self):                   # each morning
        self.on = False

    def act(self, obs):                # every 10 min, 08:00-17:00
        if obs.co2_ppm > obs.target_ppm:
            self.on = True
        elif obs.co2_ppm < obs.target_ppm - 100:
            self.on = False
        return 4.0 if self.on else 0.0  # mechanical ventilation [ACH], 0-4

result = svb.run(OnOff, svb.Scenario(days=100))
SHOWN = ["pct_time_above_limit", "air_vol_m3", "energy_kwh", "pct_at_target", "gap_vs_pid_derived", "p_holm"]
print(svb.compare(result, ["Linear-DCV"])[SHOWN].round(3).to_string())
```

[`examples/evaluate_controller.py`](examples/evaluate_controller.py) is this script. It prints,
in about 30 s on an Apple M5 with Python 3.11 (about 50 s with Python 3.10):

```
                 pct_time_above_limit  air_vol_m3  energy_kwh  pct_at_target  gap_vs_pid_derived  p_holm
OnOff                           1.550    1513.152       7.952         75.350               2.627   0.000
Linear-DCV                      0.000    3781.407      17.764         38.068              -0.136   0.001
PID-Derived                     0.068    1506.404       7.402         80.905                 NaN     NaN
Occupancy-Aware                 0.150    1356.196       6.724        100.000               0.164   0.016
```

Each value is a mean per room and day. `pct_at_target` is the time within ±75 ppm of
Occupancy-Aware's CO₂, not of the 1000 ppm target. `gap_vs_pid_derived` and `p_holm` are the
paired test of the time above the limit against PID-Derived in the two meeting rooms. On/off
control spends more time above the limit than PID-Derived for about the same outdoor air.

Seven of the paper's thirteen controllers keep the time above the limit under 0.1 %. They differ in
outdoor air, from 1,348 m³ (PID-PerRoom) to 3,781 m³ (Linear-DCV): the paper's full table is in
[docs/your-method.md](docs/your-method.md#what-to-beat). The command line scores any class in a
file the same way:

```bash
simventurebench evaluate examples/evaluate_controller.py:OnOff --compare Linear-DCV --save runs/onoff_cli
```

It prints the columns above and what each arm sees; `--all-columns` prints every column of
`compare`.

[docs/getting-started.md](docs/getting-started.md) walks through scoring, reading the table,
tuning a baseline, learning overnight, and saving runs. [docs/interface.md](docs/interface.md)
is the reference: what a controller sees and returns, and what `compare` reports.

## Baselines

Every baseline is a class in `simventurebench.baselines` that takes the room first. Its
defaults are the paper's settings: `svb.run(PIDDerived, svb.Scenario())` repeats the paper's
PID-Derived run byte for byte. Change a setting with a factory:
`svb.run(lambda room: PIDDerived(room, tau_i=80), svb.Scenario())`.

| Paper name | Class | Settings | Group |
|---|---|---|---|
| Fixed-Rate | `FixedRate` | `scale=1.0`, `ach=None` | core |
| P-Only | `POnly` | `target_ppm`, `co2_outdoor=415` | core |
| Linear-DCV | `LinearDCV` | `target_ppm`, `n_steps=10`, `co2_outdoor` | core |
| Vent-Reset | `VentReset` | `target_ppm`, `co2_outdoor` | core |
| PID-Derived | `PIDDerived` | `target_ppm`, `kp_magnitude`, `tau_i` (derived: 0.0103 ACH/ppm, 40 min), `dead_band=0`, `limit_override=False`, `co2_outdoor` | core |
| PID-PerRoom | `PIDPerRoom` | `gains` per room; the shipped ones were picked on days 0–49 of the protocol days | core |
| MPC-Forecast | `MPCForecast` | `target_ppm`, `rho=100`, `horizon=4`, `forecast="median"` or `"realised"`, `co2_outdoor` | `mpc` |
| RL-PPO | `RLPPO` | `policy`: 1–10, the paper's ten policies, or a path | `rl` |
| Occupancy-Aware | `OccupancyAware` | `target_ppm`, `co2_outdoor`; the reference: it reads the true head count | core |

`target_ppm` defaults to the scenario's target. The paper's four language-model controllers run
through their own runners, not as classes. [docs/arms.md](docs/arms.md) describes all of them,
with the command for each.

## Scenarios

`svb.Scenario` sets the days (1–100 of the protocol's 100 days, day set v1, or of four further
day sets of 100, v2–v5), the rooms, the operating target, sensor noise, a one-day occupancy
stress profile, and the plant's outdoor CO₂ and CO₂ generation. Runs on the same day set face
the same occupants on each day, so any two of them pair: they compare room by room and day by
day. The protocol itself, its rooms, limit and metrics, is in
[docs/protocol.md](docs/protocol.md).

```python
svb.Scenario(day_set="v2", sensor_noise_ppm=75, target_ppm=900)
```

## Your own method

Any controller with an `act` method runs the same way. [docs/your-method.md](docs/your-method.md)
gives the path for each kind of method:

- **Model-based, such as MPC:** the plant's equation and constants, a one-step model to call, and
  the occupancy forecast MPC-Forecast uses.
- **Reinforcement learning:** the training environment, its reward, and how a policy from any
  library is scored: [`examples/rl_policy.py`](examples/rl_policy.py).
- **Language models:** a controller that asks a model every step or every night, what a run
  costs in calls and time, and the paper's prompts:
  [`examples/llm_controller.py`](examples/llm_controller.py).
- **Learning overnight:** an `end_of_day(day)` method gets each day's readings, rates and KPIs:
  [`examples/overnight_learner.py`](examples/overnight_learner.py).

## Where does your controller land?

The paper's main table holds its thirteen controllers on the protocol's 100 days: four
rule-based ones, two PID, MPC, reinforcement learning, four language-model controllers and the
occupancy-aware reference. One command adds yours as a row, on the same days and occupants,
with the same tests:

```bash
simventurebench fetch-data                                        # the paper's runs, once
simventurebench evaluate my_controller.py:MyController --compare paper
```

In Python, `svb.compare(result, "paper")` does the same. `fetch-data` unpacks the runs, 0.5 GB,
into `results/` of the current folder, and the comparison looks for them there: run both from the
same folder, or set `SVB_HOME` to it. The table has no single winner. Lower is
better on both numbers, and they trade off: a controller that is lower than a row on one number
and no higher on the other is better than it; one that is lower on one and higher on the other
has made a different trade-off. [What to beat](docs/your-method.md#what-to-beat) ranks the
paper's rows by these trade-offs.

We would like to hear how your method scores, whether it is a tuned classical controller, a
model-based or learned one, a language model, or something new. Open an issue with the table
`compare` prints, what your controller sees, and how you chose its settings. The rules below
make results comparable.

## Reporting a fair result

- Score on the protocol's days: `svb.Scenario()`, that is day set v1, all 100 days, the default
  settings. The paper's tables use these days.
- Choose your controller's settings on other days, day sets v2–v5. Chosen on v1, they would be
  fitted to the days you report.
- Declare what your controller sees ([`information`](docs/interface.md#information-levels));
  `compare` prints it beside every row.
- Report the time above the limit and the outdoor air together; one without the other says
  little.

## Limitations

- One simulated office floor, with 14 rooms. It comes from ArchABM
  ([Martínez et al. 2022](https://doi.org/10.1016/j.buildenv.2021.108495)), where all its rooms
  were simulated. Here all 14 are simulated too, because the 60 occupants move through all of
  them, but only four are controlled and scored. Each room is a single well-mixed zone that
  exchanges no air with the others.
- CO₂ only: no temperature or humidity. The energy is estimated from the outdoor air after the
  run, not simulated.
- The outdoor CO₂ is constant at 415 ppm. The sensor has no lag or drift; Gaussian noise is
  optional.
- The 60 occupants are simulated, and their movements do not react to the air.
- One controller per room; a controller for the whole building is not supported.

## Reproducing the paper

A library install on current versions, `pip install ".[all]"`, repeats the paper's simulation
runs byte for byte, and its tables and the two validation runs to the late digits: there,
`verify` reports the main table's CSV as differing, and the figures in their bytes only. For
byte-identical tables and figures, use the versions the
paper's runs were made with, on Python 3.11 (or 3.10; torch 2.0.1 has no wheels for 3.12 and
later):

```bash
python3.11 -m venv .venv && source .venv/bin/activate
# no python3.11? uv fetches one: uv venv --python 3.11 --seed .venv && source .venv/bin/activate
# on Linux, first: pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt && pip install --no-deps -e .
```

On macOS arm64, `pip check` of a recent pip reports "torch 2.0.1 is not supported on this
platform": the wheel's metadata carries an x86_64 tag. torch installs and runs normally. On every
platform, `pip check` also reports simpy 4.0.2 against the package's `simpy>=4.1.2`: the lock
keeps the paper's version, which runs with the locked setuptools. Then:

```bash
simventurebench fetch-data     # the data deposit (78 MB, 0.5 GB unpacked) into results/
simventurebench reproduce      # every table, figure and report of the paper, ~30 s
simventurebench verify         # compares the 55 outputs with the published ones
```

Tier 0 rebuilds the outputs from the deposit, byte for byte. Tier 1 re-runs the 197
deterministic runs (`fetch-data --validation`, then `rerun --tier 1`, ~45 min on a laptop CPU), and `verify --runs` finds them
byte-identical. Tier 2 is the 42 language-model runs (~29 h with LM Studio); they repeat
statistically, LLM-Tuner byte for byte. [docs/reproducing.md](docs/reproducing.md) maps each
table and figure to its command, and every row of
[`runs_manifest.csv`](src/simventurebench/runs_manifest.csv) gives a deposited run with the
command that made it. `simventurebench --help` lists the commands.

## Documentation

| | |
|---|---|
| [docs/getting-started.md](docs/getting-started.md) | Score, compare, tune, learn overnight, save |
| [docs/your-method.md](docs/your-method.md) | What to beat; model-based, RL and language-model controllers |
| [docs/interface.md](docs/interface.md) | The controller interface, scenarios, results and `compare` |
| [docs/protocol.md](docs/protocol.md) | Rooms, days, seeds, control interval, limit and target, metrics, statistics |
| [docs/arms.md](docs/arms.md) | The arms, their settings and runs of record |
| [docs/reproducing.md](docs/reproducing.md) | Every table and figure, its command, runtime and needs |
| [docs/llm-serving.md](docs/llm-serving.md) | Serving the language models locally and hosted; what repeats and what does not |
| [docs/data-format.md](docs/data-format.md) | Run folders, files, the manifest and the checksums |
| [docs/simulator.md](docs/simulator.md) | What was changed in ArchABM, and the validation against two measured datasets |

```
src/simventurebench/
  benchmark.py, scenario.py, interface.py, comparison.py
                the library: svb.run, Scenario, the controller interface, compare
  baselines.py  the paper's baselines as classes
  protocol/     seed lists, ventilation constants, rooms and days, sensor noise, stress profiles
  sim/          the building simulator around the vendored ArchABM (sim/archabm/)
  controllers/  classical controllers, PID, MPC, the occupancy-aware reference, RL environment and policy
  llm/          the language-model controllers: prompts, schemas, providers, lesson store, tuner, rule writer
  runners/      the paper's runners, one per arm and experiment (simventurebench run ...)
  analysis/     KPIs, statistics, the paper's tables and figures
examples/       scoring, tuning, overnight learning, RL, a language-model controller
```

## Citation

See [CITATION.cff](CITATION.cff); GitHub shows it as "Cite this repository".

## Licence

Code: Vicomtech's [Non-Commercial Research Use License](LICENSE.txt), for research use only. For
commercial use, contact tech.transfer@vicomtech.org. Third-party components keep their own
licences ([THIRD-PARTY-SOFTWARE-NOTICES-AND-LICENSES.txt](THIRD-PARTY-SOFTWARE-NOTICES-AND-LICENSES.txt));
the vendored ArchABM simulator keeps its MIT licence ([NOTICE](NOTICE)). The data deposit and the
baselines' data in the package: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

## Funding

This work has been supported by the EGOKIA project, funded by the Department of Industry, Energy
Transition and Sustainability of the Basque Government through the ELKARTEK 2026 programme
(grant number KK-2026/00050).
