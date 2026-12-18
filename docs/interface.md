# The controller interface

What a controller is given, what it returns, and when it is called; what the plant does with
its rate; what a run returns and how `compare` scores it; the training environment for learned
policies. The tutorial is [getting-started.md](getting-started.md); the experiment
itself (rooms, days, limit and target, metrics, statistics) is [protocol.md](protocol.md).

```python
import simventurebench as svb

result = svb.run(MyController, svb.Scenario())   # one controller per room, the protocol's 100 days
print(svb.compare(result))                       # beside PID-Derived and Occupancy-Aware
```

## A controller

A controller is any object with an `act` method. `svb.run(factory, scenario)` builds one per
room before day 0 by calling `factory(room)` with the room's [`RoomInfo`](#roominfo);
`factory` is the controller's class, or any function that takes the room and returns a
controller.

| Method | Required | Called |
|---|---|---|
| `act(obs) -> float` | yes | at every control step in working hours: every 10 min from 08:00 to 17:00, both included, 55 times per room and day. Gets an [`Observation`](#observation) and returns the mechanical ventilation rate for the next 10 min [ACH] |
| `reset()` | no | each morning, before the day's first `act` |
| `end_of_day(day)` | no | after the day's last step, with the day's [`DayRecord`](#dayrecord); for controllers that learn overnight |

An attribute `information` declares what the controller may see (below); without it, a
controller sees the sensor only. The rooms are independent: each room's controller sees only
its own room.

```python
class OnOff:
    def __init__(self, room):          # room: svb.RoomInfo
        self.on = False

    def reset(self):
        self.on = False

    def act(self, obs):                # obs: svb.Observation
        if obs.co2_ppm > obs.target_ppm:
            self.on = True
        elif obs.co2_ppm < obs.target_ppm - 100:
            self.on = False
        return 4.0 if self.on else 0.0
```

### Information levels

| `information` | `obs.co2_ppm` | `obs.occupants` | Used by |
|---|---|---|---|
| `"sensor"` (default) | the sensor's reading, noisy under sensor noise | None | every baseline but the two below |
| `"sensor+occupancy"` | the sensor's reading | the true head count | MPC-Forecast with `forecast="realised"` |
| `"true_state"` | the true CO₂ | the true head count | Occupancy-Aware, the reference only |

A run records its level (`Result.information`), and `compare` prints it beside every arm, so a
controller that sees more than the sensor is never compared unmarked. All rooms of a run must
declare the same level.

### The rate

`act` returns a number from 0 to 4 ACH: the mechanical ventilation on top of the 0.35 ACH of
infiltration that the plant adds. The actuator has 17 levels, 0, 0.25, …, 4.
`svb.snap(rate)` rounds a rate to the nearest level; the baselines return levels. A rate
between levels is applied as it is, and the run reports the share of such rates
(`Result.off_level_share`, also a column of `compare`). A rate outside 0–4, or one that is not a
number, stops the run with an error naming the room, day and minute.

### Two rules

- **Leave Python's global `random` alone.** The simulator draws the occupants from it while the
  day runs. A controller that drew from it too would change the occupants of that day from
  then on, and its run would no longer pair with the others. `svb.run` therefore saves the
  generator's state before every build, `reset`, `act` and `end_of_day` and restores it
  afterwards, so a controller's draws cannot change the occupants. They are not independent of
  them either: they come from the same stream as the simulator's next draws. For exploration
  noise, give the controller a generator of its own, `numpy.random.default_rng(seed)`.
- **Return rates within the actuator's range and levels.** Outside 0–4 the run stops; between
  levels it goes on, and reports it (above).

## The plant

What the simulator does with a rate, for controllers that model the room. Each room is one
well-mixed box that exchanges no air with the others. Every minute, the plant advances its CO₂
concentration C [ppm] with the exact solution of the mass balance ([Peng & Jimenez 2021](https://doi.org/10.1021/acs.estlett.1c00183)):

  C(t+Δt) = C_out + (C(t) − C_out)·e^(−λΔt) + 10⁶·G·n / (λV) · (1 − e^(−λΔt)),  λ = u + λ_inf

with Δt in hours, G in m³/h, n occupants, the room's volume V [m³] (in `RoomInfo`), the
mechanical rate u set by the controller [ACH], and:

| Symbol | Value | Name in `simventurebench.protocol.ventilation` |
|---|---|---|
| λ_inf, infiltration, added to every mechanical rate | 0.35 ACH | `NATURAL_VENT_ACH` |
| C_out, outdoor CO₂, also each morning's starting CO₂ | 415 ppm | `CO2_OUTDOOR_PPM` |
| G, CO₂ generation per occupant | 20.33 L/h (0.00565 L/s): 0.005 L/s at 0 °C and 1 atm, at the simulated 20 °C and 0.95 atm | `CO2_PER_PERSON_LS` [L/s] |
| the mechanical rates | 0, 0.25, …, 4 ACH | `VENT_GRID` |

- **Timing.** At each control step the controller gets the CO₂ at the start of the interval. The
  rate it returns is held for the next 10 min, while the plant steps every minute; the step at
  17:00 sets 17:00–17:10. The occupants come and go each minute.
- **Outside working hours** the mechanical rate is 0; infiltration acts all day.
- **Controllers are not told the outdoor CO₂**, not even when a scenario changes the plant's.
  They assume 415 ppm, as the baselines do.

`step_co2` in `simventurebench.controllers.clairvoyant`, the model Occupancy-Aware plans with,
advances the CO₂ over one interval:

```python
from simventurebench.controllers.clairvoyant import step_co2
from simventurebench.protocol.ventilation import NATURAL_VENT_ACH

# small meeting room (43.2 m³), 5 people, 2 ACH for 10 min, from 900 ppm
step_co2(co2=900.0, people=5, total_ach=2.0 + NATURAL_VENT_ACH, volume=43.2, dt_h=10 / 60)  # 1067.4
```

It takes the total rate, mechanical plus infiltration, and holds the head count over the step;
one 10-min step equals ten 1-min steps of the plant.

## Scenario

`svb.Scenario` fixes what a run is scored under. It is checked when it is made: a wrong value
raises a `ValueError` that names it.

| Field | Default | Meaning |
|---|---|---|
| `days` | 100 | days from the start of the day set, 1–100 |
| `day_set` | `"v1"` | `"v1"`, the protocol's days, or one of the further sets `"v2"`–`"v5"` |
| `rooms` | `(1, 6, 9, 14)` | a subset of the four rooms |
| `target_ppm` | 1000 | the operating target every controller is told [ppm] |
| `sensor_noise_ppm` | 0 | standard deviation of the sensor's Gaussian noise [ppm]; the plant and the score use the true CO₂ |
| `stress_profile` | None | one of six one-day occupancy profiles (`protocol/stress_profiles.py`), forced into every room; needs `days=1` |
| `plant_outdoor_ppm` | 415 | the plant's outdoor CO₂, also each morning's starting CO₂ [ppm]; controllers are not told |
| `plant_generation_lh` | None | CO₂ generation per person [L/h]; None keeps the building's 20.33 |

The scoring limit (1215 ppm), the 10-min interval, the working hours and the building are not
fields: changing them would leave the protocol. Runs on the same day set face the same
occupants on each day, whatever their other settings, unless a stress profile replaces them;
so they pair room-day by room-day. `scenario.is_protocol` is True for the settings the
paper's runs of record share: any day set, the defaults otherwise.

## RoomInfo

What a controller is told about its room when it is built.

| Field | Meaning |
|---|---|
| `room` | the room's id |
| `name` | its name as the paper prints it |
| `volume_m3` | its volume [m³] |
| `design_occupancy` | its design occupancy [people] |
| `target_ppm` | the scenario's operating target [ppm] |

| `room` | `name` | `volume_m3` | `design_occupancy` |
|---|---|---|---|
| 1 | Open office | 891 | 60 |
| 6 | Small meeting room | 43.2 | 6 |
| 9 | Large meeting room | 178.2 | 24 |
| 14 | Lunch room | 405 | 60 |

## Observation

What `act` is shown at one control step.

| Field | Meaning |
|---|---|
| `co2_ppm` | the CO₂ reading [ppm]; see the information levels |
| `minute` | minute of the day, 480–1020 |
| `day` | the day's index in the run, from 0 |
| `room` | the room's `RoomInfo` |
| `interval_min` | the control interval, 10 [min] |
| `target_ppm` | the operating target [ppm] |
| `limit_ppm` | the scoring limit, 1215 [ppm] |
| `occupants` | the true head count at the levels that may see it, otherwise None |

## DayRecord

What `end_of_day` receives for its room: what LLM-Tuner is shown each night.

| Field | Meaning |
|---|---|
| `day`, `room` | as in `Observation` |
| `minutes` | the 55 control minutes, 480–1020 |
| `readings_ppm` | the CO₂ at those minutes as a logging sensor reports it; under sensor noise it is noisy, with noise of its own |
| `actions_ach` | the rates applied in the intervals ending at those minutes |
| `kpis` | the day's KPIs on those readings: `pct_time_above_limit`, `exceedance_ppm_min`, `mean_co2_ppm`, `max_co2_ppm`, `co2_compliance_rate`, `vent_ach_h`, `air_vol_m3`, `vent_efficiency` |

## Result

`svb.run` returns a `Result` and writes nothing to disk.

| Attribute | Meaning |
|---|---|
| `name` | the run's label: the `name` given to `svb.run`, else the controller's class name |
| `scenario`, `controller`, `information`, `off_level_share`, `elapsed_s` | how it was made |
| `co2`, `actions`, `people` | the traces: true CO₂ [ppm], mechanical rate [ACH], occupants; one row per (room, day), one column per 10 min of the day (minute 10, 20, …, 1440) |

- `result.kpis()`: per-room KPIs, means over the days, each with its 95 % interval half-width
  (`<metric>_ci95`); the metrics of [protocol.md](protocol.md#metrics) and more.
- `result.save(folder)` writes the paper's file layout, `<name>_co2.csv`, `<name>_actions.csv`
  and `<name>_people.csv` ([data-format.md](data-format.md)), and a `run.json` with the rest.
  `svb.load(folder)` reads it back. A folder holds one run: `save` refuses a folder with a
  `run.json`, unless `save(folder, overwrite=True)`.

## compare

```python
svb.compare(result)                                  # PID-Derived and Occupancy-Aware
svb.compare(result, ["Linear-DCV", "MPC-Forecast"])  # these as well
svb.compare(result, "paper")                         # every arm of the paper's main table
```

- **Against baselines.** Runs the named baselines (their names as the paper prints them) under
  the result's scenario and keeps them in memory for the next call. PID-Derived, the baseline
  of the test, and Occupancy-Aware, the reference of "time near", are always added. Per 100
  days a baseline takes about 10 s, MPC-Forecast about 70 s and RL-PPO about 15 s for each of
  its ten policies. MPC-Forecast needs the `mpc` install group and RL-PPO the `rl` group;
  without it, `compare` stops with an ImportError.
- **Against the paper.** Loads every arm of record of the main table (Table 3) and adds the
  result as one more row. Needs `simventurebench fetch-data` and a result on the protocol's
  100 days (day set v1) with the default settings.

One row per arm, the result first:

| Column | Meaning |
|---|---|
| `pct_time_above_limit`, `air_vol_m3`, `energy_kwh`, `pct_at_target`, `actuator_travel_ach` | means per room-day: time above the limit [%], outdoor air [m³], estimated energy [kWh], time within ±75 ppm of Occupancy-Aware's CO₂, not of the target [%], actuator travel [ACH] |
| `<metric>_ci95` | the half-width of each mean's 95 % interval over days |
| `gap_vs_pid_derived` | the paired difference in time above the limit to PID-Derived in the two meeting rooms [percentage points] |
| `p`, `p_holm` | its Wilcoxon signed-rank p-value, and Holm-corrected over the table's comparisons |
| `information`, `off_level_share` | as in `Result` |

`compare` refuses runs that are not paired: every arm's occupants must be those of the
reference, day by day. It also refuses a result named like one of the table's arms.

## Learned policies

`baselines.PolicyController(room, policy)` runs any policy on RL-PPO's observation, whatever
library trained it. `policy` is a function from the observation, a float32 array of five
values, to a level index 0–16, the position of a rate in `VENT_GRID`.
`controllers.rl_controller.ppo_policy(model)` makes one from a stable-baselines3 model.
`baselines.RLPPO(room, policy=n)` is one of the paper's ten policies, `n` = 1–10, or a
stable-baselines3 PPO file given by its path.

The observation (`ObservationTracker` in `controllers/rl_controller.py`), where 800 ppm is the
limit's height above outdoor air:

| Index | Value | Scaled as |
|---|---|---|
| 0 | the reading against the target | (CO₂ − target) / 800 |
| 1 | the target's height above outdoor CO₂ | (target − 415) / 800 |
| 2 | the change since the last reading | ΔCO₂ [ppm] / 100; 0 at the day's first step |
| 3 | the previous rate | rate [ACH] / 4; 0 at the day's first step |
| 4 | the time of day | (minute − 480) / 540: 0 at 08:00, 1 at 17:00 |

### The training environment

`svb.TrainingEnv` is the Gymnasium environment the paper's policies were trained on; it needs
the `rl` install group. `gym.make("simventurebench.controllers.rl_env:SimVentureBench/Ventilation-v0")`
imports the module that registers it.

- **Episode:** one room over one working day, 55 steps from 08:00 to 17:00. `terminated` is
  True after the 17:00 step; `truncated` is always False.
- **Action:** `Discrete(17)`; index i is 0.25·i ACH.
- **Observation:** the five values above, in `Box(-10, 10, (5,), float32)`.
- **Reward** per step: −(0.01·|e| + 0.05·max(0, e) + 0.005·u), with e the CO₂ after the step
  minus the target [ppm] and u the mechanical rate [ACH] (`rl_env.reward`).
- **At each reset** the environment's own generator draws the room (1, 6, 9 or 14), a target
  from 915 to 1215 ppm, and the day, from the seeds 10,000,000 to 2³¹ − 1. Every day set of
  `svb.Scenario` was drawn below 10,000,000, so no training day is a scored day.
- **`info`** holds `room`, `day_seed`, `target`, `co2` and `people`. `people` is the true head
  count: a policy that uses it sees more than the sensor and declares `"sensor+occupancy"`.
- **Arguments:** `rooms`, `timestep` (10 min), `config` and `target_range` ((915, 1215) ppm).

Training differs from scoring in two ways: the policy sees the true CO₂, where scoring gives it
the scenario's sensor reading (the same, unless the scenario adds noise); and the target is
drawn, where scoring fixes it (1000 ppm by default). Evaluate a trained policy through
`svb.run`, as [`examples/rl_policy.py`](../examples/rl_policy.py) does.

The paper's ten policies load, act and train on with any Python version. Their files hold no
Python code: stable-baselines3 stores two training settings, `clip_range` and `lr_schedule`, as
code tied to the Python that saved them, and these were removed. Loading takes PPO's defaults
for both (0.2 and 3e-4), the values the policies were trained with.

## Logging

The simulator logs every occupant's event to Python's root logger at INFO. A script that
sets the root logger to INFO, as `logging.basicConfig(level=logging.INFO)` does, prints
thousands of lines per simulated day; set your own loggers to INFO instead.

## Terms

| Term | Meaning |
|---|---|
| arm | one controller under the protocol, as the paper compares them, for example PID-Derived |
| run of record | the deposited run an arm's numbers in the paper come from |
| day set | 100 simulated days: v1 are the protocol's days, v2–v5 further sets for tuning and checks |
| room-day | one room on one day; the paired test compares arms room-day by room-day |
| information level | what a controller may see: the sensor only, also the head count, or the true state |
| reference | Occupancy-Aware: the least air that keeps the CO₂ at the target over the next step, knowing the true head count. It is not a lower bound; some arms use less air |
