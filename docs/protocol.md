# The protocol

Every arm runs the same experiment; only the way the mechanical ventilation rate of a room is
chosen differs. The constants live in `src/simventurebench/protocol/`: `building.py` (the 14
rooms, read from the building file), `config.py` (the scored rooms, days, interval), `seeds.py`
(the days), `ventilation.py` (actuator, CO₂ physics, limit and target).

## Building and rooms

One simulation of a 14-room office floor with 60 occupants (`sim/archabm/config_min_RL.json`).
The floor comes from ArchABM ([Martínez et al. 2022](https://doi.org/10.1016/j.buildenv.2021.108495)),
where all its rooms were simulated. Each occupant follows a chain of events (work, meetings,
coffee breaks, lunch) drawn from schedule windows with random durations, at a resolution of
1 min. Occupants move through all 14 rooms, so the head count in a room depends on where people
are in the whole building, and every room is simulated. Four rooms are controlled and scored.
The other ten are neither controlled nor scored. Rooms exchange no air, so the other ten do not
change the CO₂ of the four:

| Room | Use | Volume | Design occupancy |
|---|---|---|---|
| 1 | open office | 891 m³ | 60 |
| 6 | small meeting room | 43.2 m³ | 6 |
| 9 | large meeting room | 178.2 m³ | 24 |
| 14 | lunch room | 405 m³ | 60 |

They span a twentyfold range in volume and three patterns of use: steady, intermittent and one
daily peak. Rooms exchange no air; the four are independent single-zone systems sharing one
population.

## Days and pairing

Every arm runs on the same 100 days, the protocol days (seed list `v1-100d`). Day *i* is
generated with seed *i* of the list for every arm, and occupancy does not depend on CO₂ or
ventilation, so all arms face identical occupancy. This pairs every comparison; the main table
stops if an arm's occupancy file differs from the reference's.

| Seed list | Drawn as |
|---|---|
| `v1-100d` | sorted `random.Random(20260823).sample(range(1_000_000, 9_999_999), 100)` |
| `v2-100d` | the same with seed 20261113 |
| `v3-100d` … `v5-100d` | 320 draws with seed 20261114, entries of v1 and v2 removed, the first 300 split in draw order, each sorted |

`--day-set v2` … `v5` on `simventurebench run` selects a further set (environment variable
`SVB_SEED_LIST`). The RL policies were trained on days drawn from [10,000,000, 2³¹ − 1], disjoint
from all evaluation days.

## Control

- **Working hours** 08:00–17:00 (minutes 480–1020). A controller decides every 10 min, 55 times
  per room and day, counting both ends. Outside working hours only infiltration acts.
- **Observation.** The CO₂ concentration of the room. No arm has an occupancy sensor; MPC uses a
  forecast (the per-room median occupancy profile) and the occupancy-aware reference reads the
  true head count. One check runs MPC-Forecast with the true head count instead
  (`--mpc-true-occupancy`).
- **Action.** The mechanical ventilation rate for the next interval, one of 17 levels from 0 to
  4 ACH in steps of 0.25, on top of the infiltration the plant adds itself.
- **The plant.** How the CO₂ responds to a rate, its constants, each morning's start at outdoor
  air, and the timing of a step: [interface.md](interface.md#the-plant).

## Limit and target: two numbers, never one

- The **limit**, against which every arm is scored, is 1215 ppm: 800 ppm above outdoor air, the
  Category II value of EN 16798-1 (`CO2_SCORING_LIMIT`).
- The **target**, which every arm with a setpoint tracks and every prompt names, is 1000 ppm
  (`CO2_OPERATING_TARGET`).

A controller that tracks the concentration it is scored against oscillates about it and spends
time above it by construction. The margin of 215 ppm is a per-arm setting that the sweeps vary
(`--co2-target`); the limit is fixed.

## Metrics

Per room and day, over the working hours (`analysis/kpi.py`, `compute_kpis`):

| Metric | Column | Definition |
|---|---|---|
| Time above the limit [%] | `pct_time_above_limit` | share of the 55 samples with CO₂ > 1215 ppm |
| Exceedance [ppm·min] | `exceedance_ppm_min` | integral of CO₂ above the limit |
| Outdoor air [m³] | `air_vol_m3` | Σ mechanical ACH × Δt/60 h × room volume; infiltration excluded |
| Estimated energy [kWh] | `energy_kwh` | conditioning of that air plus fan power, after [Li & Cai 2022](https://doi.org/10.1016/j.buildenv.2022.109232), Eq. 19: COP 2.5; enthalpies 48.7 and 79.3 kJ/kg; fan 11 kW at 7800 m³/h, sized for 1.2 × the maximum rate of 4 ACH; fan exponent 2 |
| Near occupancy-aware [%] | `pct_at_target` | share of samples within ±75 ppm of the occupancy-aware reference's CO₂, not of the target |
| Actuator travel [ACH] | `actuator_travel_ach` | Σ of absolute rate changes |

## Statistics

- **Means** over the 100 days of the four-room mean, with a 95 % interval from Student's t over
  the daily means. RL-PPO's ten policies are averaged per room and day first.
- **Paired tests** against PID-Derived: Wilcoxon signed-rank on the room-day differences in
  the two meeting rooms, where nearly all time above the limit occurs, Holm-corrected over the comparisons of the table
  (`analysis/main_table.py`, `analysis/figures.py`).
- **Cross-fit.** PID-PerRoom selects its gains per room on one half of the protocol days and
  is scored on the other half, in both directions, so that every day is scored with gains
  selected without it (`per_room_oracle_crossfit.csv`).

## Robustness

- **Sensor noise.** Gaussian noise of σ = 25, 75 or 105 ppm on the controller's reading only
  (`--sensor-sigma`; `protocol/sensor_noise.py`); the plant and the score use the true CO₂.

Two further options change the test itself; the paper uses neither, and the data deposit holds no
runs of them:

- **Stress profiles.** Six one-day occupancy profiles after the method of test of
  [Pistochini et al. 2023](https://doi.org/10.1016/j.enbuild.2023.113717), step and gradual at three densities (`--stress-profile`; `protocol/stress_profiles.py`).
- **Plant assumptions.** Outdoor CO₂ of 500 ppm, with or without telling the controller
  (`--plant-outdoor`, `--controller-outdoor`), and a different generation rate
  (`--plant-generation-lh`).
