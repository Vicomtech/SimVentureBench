# Getting started

Six steps: install, score a controller, read the comparison, tune a baseline, learn
overnight, save and load. Each runs in under a minute on a laptop (an Apple M5 with Python 3.11;
Python 3.10 takes about half as long again), and each has a script in [`examples/`](../examples). The reference for every name used here is
[interface.md](interface.md).

## 1. Install

Python 3.10 or later:

```bash
git clone https://github.com/Vicomtech/SimVentureBench.git && cd SimVentureBench
pip install .
```

The core install covers this tutorial. MPC-Forecast needs `pip install ".[mpc]"`, RL-PPO
`".[rl]"` (see the [README](../README.md#install) for the install groups).

## 2. Score a controller

A controller is a class with an `act` method. `svb.run` builds one per room, calls `reset`
each morning and `act` every 10 min from 08:00 to 17:00, and simulates what the rates do to
the room's CO₂:

```python
import simventurebench as svb

class OnOff:
    def __init__(self, room):
        self.on = False

    def reset(self):
        self.on = False

    def act(self, obs):
        if obs.co2_ppm > obs.target_ppm:
            self.on = True
        elif obs.co2_ppm < obs.target_ppm - 100:
            self.on = False
        return 4.0 if self.on else 0.0  # mechanical ventilation [ACH], 0-4

result = svb.run(OnOff, svb.Scenario(days=100))
```

`obs` holds the room's CO₂ reading, the minute and day, the room's description, the
operating target (1000 ppm) and the scoring limit (1215 ppm). `result` holds each room's
CO₂, rates and occupants every 10 min of each day; nothing is written to disk. The same controller in a file runs from
the command line too:

```bash
simventurebench evaluate examples/evaluate_controller.py:OnOff
```

## 3. Read the comparison

`svb.compare` runs the baselines you name under the same scenario, and always adds
PID-Derived and Occupancy-Aware. [`examples/evaluate_controller.py`](../examples/evaluate_controller.py)
does it for OnOff beside Linear-DCV (31 s):

```python
SHOWN = ["pct_time_above_limit", "air_vol_m3", "energy_kwh", "pct_at_target", "gap_vs_pid_derived", "p_holm"]
print(svb.compare(result, ["Linear-DCV"])[SHOWN].round(3).to_string())
```

```
                 pct_time_above_limit  air_vol_m3  energy_kwh  pct_at_target  gap_vs_pid_derived  p_holm
OnOff                           1.550    1513.152       7.952         75.350               2.627   0.000
Linear-DCV                      0.000    3781.407      17.764         38.068              -0.136   0.001
PID-Derived                     0.068    1506.404       7.402         80.905                 NaN     NaN
Occupancy-Aware                 0.150    1356.196       6.724        100.000               0.164   0.016
```

- **The first four values are means per room and day**, over the 100 days and the four rooms.
  `compare` also gives each one's 95 % interval, in the `_ci95` columns left out here.
- **`pct_time_above_limit`**: the share of the day's 55 control steps with the room's true
  CO₂ above the limit of 1215 ppm. **`air_vol_m3`**: the outdoor air the mechanical
  ventilation brought in. **`energy_kwh`**: the estimated energy to condition and move that air.
- **`pct_at_target`**: the share of those steps within ±75 ppm of Occupancy-Aware's CO₂, not of
  the 1000 ppm target.
  Occupancy-Aware is the reference: it knows the true head count, and supplies the least
  air that holds the target.
- **`gap_vs_pid_derived`** and **`p_holm`**: the paired test. For each meeting-room day, the
  arm's time above the limit minus PID-Derived's on the same day; the gap is their mean, in
  percentage points. The p-value is Wilcoxon's signed-rank test on those differences,
  Holm-corrected over the rows.

Here OnOff spends 1.6 % of the day above the limit against PID-Derived's 0.07 %, for about
the same outdoor air; in the meeting rooms the gap is 2.6 points, p < 0.001. Linear-DCV stays
below the limit with 2.5 times PID-Derived's air. Every arm faced the same occupants on every
day, so these differences come from the controllers alone. The metrics and tests are defined
in [protocol.md](protocol.md#metrics).

## 4. Tune a baseline

The baselines are classes in `simventurebench.baselines`, with the paper's settings as
defaults. Change one through a factory, a function from the room to the controller:

```python
from simventurebench.baselines import PIDDerived

svb.run(lambda room: PIDDerived(room, tau_i=80), svb.Scenario(sensor_noise_ppm=75))
```

Pick a setting on other days than the ones you report: on the same days, the pick is fitted
to them ([reporting a fair result](../README.md#reporting-a-fair-result)). [`examples/tune_pid.py`](../examples/tune_pid.py) tries three integral times for
PID-Derived under 75 ppm of sensor noise on day set v2, picks the one with the least time above
the limit, and scores it on the protocol's days (46 s):

```
Tuning on day set v2, means over rooms:
           pct_time_above_limit  air_vol_m3
tau_i_min                                  
20.0                      2.400    1676.466
40.0                      2.309    2002.203
80.0                      2.505    2498.064

Scored on the protocol's days:
                 pct_time_above_limit  air_vol_m3  energy_kwh  gap_vs_pid_derived  p_holm
pid_tau_i_40                    2.205    1992.447       9.611               0.000     1.0
PID-Derived                     2.205    1992.447       9.611                 NaN     NaN
Occupancy-Aware                 0.150    1356.196       6.724              -4.109     0.0
```

The pick is PID-Derived's own 40 min, so its row on the protocol's days is PID-Derived's. On
the tuning days, a shorter integral time saves a sixth of the air for slightly more time above
the limit; which to prefer is the user's trade-off, not the benchmark's. `compare` runs the
baselines under the result's scenario, so PID-Derived here has the same noisy sensor.
Occupancy-Aware reads the true CO₂ and is unaffected.

## 5. Learn overnight

A controller with an `end_of_day(day)` method is called after each day's last step with the
day's readings, rates and KPIs, and can change itself for the next day. This is where the
paper's LLM-Tuner and LLM-Rules act; [`examples/overnight_learner.py`](../examples/overnight_learner.py)
does it with a rule (23 s):

```python
class NightlyThreshold:
    def __init__(self, room):
        self.target = room.target_ppm
        self.threshold = room.target_ppm

    def act(self, obs):
        return 4.0 if obs.co2_ppm > self.threshold else 0.5

    def end_of_day(self, day):          # day: svb.DayRecord
        if day.kpis["pct_time_above_limit"] > 0:
            self.threshold -= 25.0
        else:
            self.threshold = min(self.threshold + 25.0, self.target)
```

```
                  pct_time_above_limit  air_vol_m3  energy_kwh  gap_vs_pid_derived  p_holm
NightlyThreshold                 0.900    2750.922      12.855               1.436   0.000
PID-Derived                      0.068    1506.404       7.402                 NaN     NaN
Occupancy-Aware                  0.150    1356.196       6.724               0.164   0.016

Threshold after the last night [ppm]: room 1 1000, room 6 900, room 9 950, room 14 1000
```

Each room's controller learns on its own: the small meeting room ends the 100 days at 900 ppm,
the open office back at the target. The constant 0.5 ACH below the threshold costs air all
day. The readings it learns from are those of a logging sensor, noisy if the scenario's sensor
is; Python's global `random` must be left alone ([interface.md](interface.md#two-rules)).

## 6. Save and load

```python
result.save("runs/onoff")             # OnOff_co2.csv, OnOff_actions.csv, OnOff_people.csv, run.json
again = svb.load("runs/onoff")
svb.compare(again, ["Linear-DCV"])
```

The files have the layout of the paper's runs ([data-format.md](data-format.md)), so the
paper's own analysis can read them. `simventurebench evaluate … --save DIR` saves the run of
the command line. Neither replaces a run already saved in the folder, unless told to
(`overwrite=True`, `--overwrite`). With the paper's data fetched (`simventurebench fetch-data`), a run on the
protocol's 100 days with the default settings takes its place in the paper's main table:

```python
svb.compare(result, "paper")          # every arm of Table 3, same days, same tests
```
