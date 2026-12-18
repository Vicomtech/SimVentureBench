# Bring your own method

How to score a controller of your own beside the paper's, by kind of method. Any controller
with an `act` method runs the same way ([getting-started.md](getting-started.md)); the reference
for every name is [interface.md](interface.md), and the rules for a fair result are in the
[README](../README.md#reporting-a-fair-result).

## What to beat

The paper's main table (Table 3): every arm on the protocol's 100 days (day set v1), means per
room and day, ranked by trade-off front. Front 1 holds the arms that no other arm beats on both
numbers, that is, at least as good on both and better on one. Front 2 holds those that only
front 1 beats, and so on. Within a front, the arms run from the least time above the limit to
the least outdoor air.

| Front | Arm | Time above the limit [%] | Outdoor air [m³] | Energy [kWh] |
|---|---|---|---|---|
| 1 | P-Only | 0.000 | 3,711 | 17.41 |
| 1 | PID-PerRoom | 0.027 | 1,348 | 6.61 |
| 2 | Linear-DCV | 0.000 | 3,781 | 17.76 |
| 2 | LLM-Rules | 0.036 | 1,789 | 8.59 |
| 2 | RL-PPO | 0.058 | 1,756 | 8.63 |
| 2 | PID-Derived | 0.068 | 1,506 | 7.40 |
| 2 | LLM-Tuner | 0.091 | 1,437 | 6.97 |
| 2 | MPC-Forecast | 0.223 | 1,369 | 6.73 |
| 3 | LLM-Lessons | 1.482 | 1,870 | 9.25 |
| 3 | LLM-Step | 4.891 | 1,683 | 7.89 |
| 4 | Vent-Reset | 3.550 | 2,337 | 10.92 |
| 5 | Fixed-Rate | 32.568 | 3,208 | 14.09 |
| reference | Occupancy-Aware | 0.150 | 1,356 | 6.72 |

- Read the fronts as groups, not places. Within fronts 1 and 2 the times above the limit differ
  by a few samples, and a different operating target would change the fronts.
- Occupancy-Aware is a reference, not a lower bound, and is not ranked. It plans one step ahead
  with the true head count, which no other arm of the table sees; PID-PerRoom uses less air.
- PID-PerRoom's row is cross-fit: each half of the days is scored with gains picked on the other
  half. The `PIDPerRoom` class uses the gains picked on days 0–49, so on day set v1 it prints
  other numbers.
- RL-PPO's row is the mean of its ten policies.
- `simventurebench fetch-data`, then `simventurebench reproduce`, rebuilds this table.
  `svb.compare(result, "paper")` adds your run to it, with the same days and tests.

## Model-based controllers (MPC and others)

The plant is one well-mixed box per room. Its equation, constants and timing are in
[interface.md](interface.md#the-plant). A model needs two things the observation does not give:

- **The outdoor CO₂.** Controllers are not told it. Assume 415 ppm (`CO2_OUTDOOR_PPM`), as the
  baselines do.
- **The occupants.** At the default information level a controller sees no head count. Estimate
  it from the CO₂ (the plant equation, solved for the generation), or forecast it.

`step_co2` is the plant's update over one interval. This predicts the next reading for each of
the 17 levels:

```python
from simventurebench.controllers.clairvoyant import step_co2
from simventurebench.protocol.ventilation import NATURAL_VENT_ACH, VENT_GRID

def predict(co2, people, room):
    """The CO2 after the next 10 min [ppm], for each mechanical rate [ACH]."""
    return {u: step_co2(co2, people, u + NATURAL_VENT_ACH, room.volume_m3, 10 / 60) for u in VENT_GRID}
```

Four details are easy to miss: `step_co2` takes the **total** rate, the mechanical rate plus the
0.35 ACH of infiltration; the step is in hours; the head count is held over the step; and it
works on single numbers, so to evaluate many candidate rates or sequences at once, write the same
equation with numpy.

**The occupancy forecast.** MPC-Forecast forecasts with each room's median head count per minute
of the day, over 500 simulated days. The file ships with the package, and any controller may use
it; a fixed forecast keeps the default information level, `"sensor"`. The 500 days do not come
from the protocol's seed lists; that run was not seeded, so the file cannot be rebuilt exactly.
It is a median over days, so on any one day the true head count can be far from it. The
measured CO₂ has to correct it, for example through a head count estimated from the last
interval's rise with the plant equation.

```python
import pandas as pd
from simventurebench.baselines import MPC_FORECAST_PROFILES

profiles = pd.read_csv(MPC_FORECAST_PROFILES, index_col="room")   # rooms 1, 6, 9, 14 x minutes 0-1439
expected = profiles.loc[room.room].to_numpy()                      # expected[minute]: median head count
```

A controller that reads the true head count at each step declares
`information = "sensor+occupancy"`.

**MPC-Forecast** needs the `mpc` install group; without it, `compare(result, ["MPC-Forecast"])`
stops with an ImportError, and the table above gives its row in the paper. It solves, at each step, for the least mechanical air over
the next 4 steps: its stage cost is the rate over 4 ACH, and CO₂ above the target is a soft
constraint whose violation costs `rho` = 100 per ppm. It forecasts the occupants with the median
profile; `MPCForecast(room, forecast="realised")` holds the true current head count over the
horizon instead, and is marked `"sensor+occupancy"`.

## Reinforcement learning

Train on `TrainingEnv`, wrap the trained policy in `PolicyController`, and score it with
`svb.run`. [`examples/rl_policy.py`](../examples/rl_policy.py) does all three with
stable-baselines3. A policy from another library goes in the same way: `PolicyController` takes
any function from the observation to a level index. The environment's observation, action,
reward and episode are in [interface.md](interface.md#the-training-environment).

- **Your own reward.** Wrap the environment, and recompute the reward from `info`:

  ```python
  import gymnasium as gym
  from simventurebench.protocol.ventilation import VENT_GRID

  class MyReward(gym.Wrapper):
      def step(self, action):
          obs, _, terminated, truncated, info = self.env.step(action)
          error = info["co2"] - info["target"]
          return obs, -(abs(error) / 100 + 0.01 * VENT_GRID[int(action)]), terminated, truncated, info

  env = MyReward(gym.make("simventurebench.controllers.rl_env:SimVentureBench/Ventilation-v0"))
  ```

- **Your own observation.** `PolicyController` feeds RL-PPO's five values. For other features,
  write a controller class whose `act` builds them from the `Observation` and calls your policy,
  and build the same features in a wrapper for training. A feature from `info["people"]` is the
  true head count: the controller then declares `"sensor+occupancy"`.
- **The paper's training settings.** PPO with `runners.train_rl.PPO_KWARGS` (256 steps per
  environment and update, batch 256, γ = 0.95, no entropy bonus), 1,000,000 steps over 8
  environments, the reward normalised by `VecNormalize`, one policy per seed 1–10. One policy
  took about 7 min on a laptop CPU. `simventurebench run train-rl --seed 11 --out runs/my_ppo`
  trains one with these settings and saves `runs/my_ppo/model.zip`, which
  `RLPPO(room, policy="runs/my_ppo/model.zip")` scores; `--help` lists the options.
- **Training days are never scored days**: the environment draws them from a seed range apart
  from every day set.

## Language-model controllers

A language-model controller is a controller like any other: a class whose `act` asks the model
for a rate at every step, or whose `end_of_day` asks it once a night how to change the
controller for the next day. [`examples/llm_controller.py`](../examples/llm_controller.py) is a
step-wise one. It runs with a stand-in for the model on the core install, or with a model that
LM Studio serves.

- **Calls and time.** A step-wise controller makes 55 calls per room and day: 22,000 for the
  protocol's 100 days and four rooms. A nightly one makes at most one per room and night, 400.
  `svb.run` makes the calls one after another, with no time limit of its own; the paper's
  runners for LLM-Step, LLM-Lessons and LLM-Rules make four at a time. At the paper's 1.03 s per call ([llm-serving.md](llm-serving.md)),
  a step-wise run takes about 6 h 18 min and a nightly one about 7 min. Try
  `svb.Scenario(days=2)` first.
- **Failures.** `act` must return a number from 0 to 4; anything else stops the run. When the
  model's call fails or its reply holds nothing usable, keep what you had: the paper's LLM-Step
  keeps its current rate, LLM-Tuner its current gains for the next day, and both count the
  failure. Do the same in `act` and in `end_of_day`, and count yours.
- **Repeatability.** Use temperature 0, and record your prompts and replies yourself: `svb.run`
  keeps only the rates. Even so, a language-model run does not repeat exactly
  ([llm-serving.md](llm-serving.md#what-a-run-depends-on)).
- **The paper's prompts** are in `simventurebench.llm.prompts`, named after the development phase
  that introduced them. LLM-Step's are `control_system_prompt()`, its system prompt filled in
  with the target and the limit, and `PHASE2_USER_TEMPLATE_WITH_TREND`, its message at each step;
  the example uses both. LLM-Lessons' are the `PHASE6_` ones, LLM-Rules' the `PHASE7_STRATEGY_`
  ones; LLM-Tuner's is in `llm/pid_tuner.py`. `simventurebench reproduce` writes each prompt as
  sent to `outputs/supplement/prompt_*.txt`.
- **Ask for a structured reply.** LLM-Step asks for `{"ach_rate": …}`, the `ControlOutput` schema
  of `llm.schemas`; `llm.providers.json_schema_response_format(ControlOutput)` is the request for
  it. Without it the model answers in prose, which is several times slower and harder to read.
  The example asks for it the same way, but it is not LLM-Step itself, which calls the model
  through agno.
- **Serving.** `simventurebench.llm.providers.build_openai_compatible_client("lmstudio")` returns
  an OpenAI client for LM Studio, with a 60 s timeout per call; `"openrouter"` for OpenRouter.
  It needs the `llm` install group. `LMSTUDIO_BASE_URL` points it at another OpenAI-compatible
  server. Serving the paper's model is in [llm-serving.md](llm-serving.md).
- **Against the paper's language-model arms.** `svb.compare(result, "paper")` adds them, with the
  other arms of Table 3. It needs `simventurebench fetch-data` and a run on day set v1, all 100
  days, with the default settings. The paper's own arms run through their runners
  ([arms.md](arms.md#language-model-arms)).

## Learning overnight

Any controller can change itself after each day through an `end_of_day(day)` method, which gets
the day's readings, rates and KPIs: [getting-started.md](getting-started.md#5-learn-overnight).
