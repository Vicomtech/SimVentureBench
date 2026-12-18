# The arms

An *arm* is one controller run under the [protocol](protocol.md). Each has a key (used on the
command line and in folder names) and a printed name (used in the paper). `simventurebench list`
prints them; `src/simventurebench/arms.py` is the registry of keys, names, row order, runs of
record and styles: each arm has one colour, marker and line style, which every figure uses.

## Classical arms and the reference

Code: `controllers/classical_controllers.py`, `controllers/pid_controller.py`,
`controllers/mpc_controller.py`, `controllers/clairvoyant.py`; runner `runners/classical.py`.
Each is also a class in `simventurebench.baselines`, for `svb.run`, with the paper's settings
as defaults and the other settings as arguments (the [README](../README.md#baselines) lists
them). `PIDPerRoom` uses the gains picked on days 0–49, as the paper does on the further day
sets; on the protocol days those days are in-sample, and the paper's row there is the
cross-fit.

| Paper name | Key | Class | What it does | Run of record |
|---|---|---|---|---|
| Fixed-Rate | `fixed_rate` | `FixedRate` | the ASHRAE 62.1 design rate at design occupancy, all day | `fixed_rate` |
| P-Only | `p_only` | `POnly` | linear from 0 ACH at 415 ppm to 4 ACH at the target | `p_only` |
| Linear-DCV | `linear_dcv` | `LinearDCV` | CO₂-threshold demand-controlled ventilation in 10 steps ([Lu, Lü & Viljanen 2011](https://doi.org/10.1016/j.enbuild.2011.06.005), Eq. 5) | `linear_dcv` |
| Vent-Reset | `vent_reset` | `VentReset` | occupancy back-solved from CO₂ and the previous rate ([Lu et al. 2022](https://doi.org/10.1016/j.buildenv.2022.109455), Eq. 3–4) | `vent_reset` |
| PID-Derived | `pid_derived` | `PIDDerived` | PI with one gain for all rooms, derived by the SIMC rule from the plant (\|k_p\| 0.0103 ACH/ppm, τ_i 40 min) | `pid_derived` |
| PID-PerRoom | `pid_per_room` | `PIDPerRoom` | per-room gains selected on a 70-point grid, scored by cross-fit: each half of the protocol days with the gains selected on the other half; the further day sets with the gains selected on days 0–49 | `pid_gain_grid` (`run pid-per-room`) |
| MPC-Forecast | `mpc_forecast` | `MPCForecast` | do-mpc/CasADi, horizon 4 steps, soft constraint at the target, forecast = median occupancy profile | `mpc_forecast` |
| RL-PPO | `rl_ppo` | `RLPPO` | PPO (stable-baselines3), ten policies from ten training seeds, averaged per room-day | `rl_ppo_policy1` … `policy10` |
| Occupancy-Aware | `occupancy_aware` | `OccupancyAware` | the least air that keeps CO₂ at the target over the next step, knowing the true head count; the reference, not a proposed controller | `occupancy_aware` |

## Language-model arms

Code: `llm/`; model and client construction only in `llm/providers.py`, every prompt in
`llm/prompts.py`, every output schema in `llm/schemas.py`. The model of record is Ministral 8B
(Q4_K_M) served by LM Studio ([llm-serving.md](llm-serving.md)).

| Paper name | Key | When the model acts | What it decides | Run of record |
|---|---|---|---|---|
| LLM-Step | `llm_step` | every control step | the rate, from CO₂, its trend, the time of day and the current rate; no memory across days | `llm_step` |
| LLM-Lessons | `llm_lessons` | every control step, plus a nightly reflection | as LLM-Step, with up to five lessons a nightly reflection distils from the day and a rule-based evaluator checks | `llm_lessons` |
| LLM-Tuner | `llm_tuner` | once per night | the gain and integral time of a PID that runs the day, at most 15 % change per parameter and night | `llm_tuner` |
| LLM-Rules | `llm_rules` | once per night | a bounded table of CO₂ thresholds and rates that a coded controller applies the next day, shown the air it wasted | `llm_rules` |

`simventurebench run <key>` runs the configuration of record into its folder of record; the
language-model runners refuse to overwrite a saved run unless given `--overwrite`, so give
`--output-dir` for a new one.
`--model` takes any id the provider serves, and `--provider` (all but LLM-Lessons) picks
LM Studio, OpenRouter or Anthropic; `LMSTUDIO_BASE_URL` points the LM Studio client at any
OpenAI-compatible server ([llm-serving.md](llm-serving.md)):

```bash
simventurebench run llm_tuner --model qwen3.5-9b --output-dir results/llm_tuner_qwen
```

Every runner prints its options with `simventurebench run <key> --help`. To write a
language-model controller of your own instead, see [your-method.md](your-method.md#language-model-controllers).

## Adding a controller

A controller of your own needs no registration: write a class with an `act` method and score
it with `svb.run` and `svb.compare` beside any arm, on the same days
([getting-started.md](getting-started.md), [interface.md](interface.md)).

To put a new arm into the paper's own tables and figures, add an `ArmSpec` to `ARMS` in
`runners/classical.py` and an `Arm` with its printed names to `ARMS` in `arms.py`, run it,
and run `simventurebench reproduce`; `verify` then reports the tables that changed. The
`ArmSpec` controller is called as `controller(co2, dt)` and `reset()`; the flags `needs_time`,
`needs_people` and `reset_needs_co2` add the minute, the true head count or the morning's CO₂.
