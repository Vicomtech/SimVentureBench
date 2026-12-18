# The simulator

The plant every arm controls is [ArchABM](https://github.com/Vicomtech/ArchABM)
([Martínez et al. 2022](https://doi.org/10.1016/j.buildenv.2021.108495)), an agent-based simulator of how people use a building, vendored under
`src/simventurebench/sim/archabm/` with its MIT licence. `sim/simulator.py` wraps it as
`BuildingSimulator`, the interface the runners drive.

## What was changed

- **Stepping.** ArchABM advances by discrete events. This version advances every room every
  minute, so a controller can act at a fixed interval.
- **The CO₂ update.** ArchABM's published update returns the mean concentration over an event,
  which suits the exposure of its occupants; a controller needs the concentration at the end of
  each step. Each room is advanced every minute with the exact solution of the well-mixed mass
  balance ([Peng & Jimenez 2021](https://doi.org/10.1021/acs.estlett.1c00183)), which reproduces its steady state at any update interval. The
  equation and its constants are in [interface.md](interface.md#the-plant).
- **Ventilation input.** Each controlled room takes a mechanical rate per step; outside working
  hours only infiltration acts. CO₂ resets to outdoor every morning, and each day is seeded from
  the protocol's seed list.
- **Building.** One configuration, `config_min_RL.json`: 14 rooms, 60 occupants. Its rooms and
  their areas are those of ArchABM's example office floor, where all rooms were simulated. All
  14 are simulated here too, because occupants move through them, but only four are controlled
  and scored ([protocol](protocol.md#building-and-rooms)). `protocol/building.py` reads each
  room's name, area, height and design occupancy from this file, and the rest of the code takes
  them from there.
  Its 61st person is ArchABM's clock: an agent in the pseudo-place `time` (`building1000`) whose
  one-minute events trigger the CO₂ update of every room; it occupies no room.
- **Removed.** ArchABM's other aerosol models (`aerosol_model_maxplanck.py`,
  `aerosol_model_mit.py`), its configuration helper `config.py` and its example `config.json`.

Rooms exchange no air and recirculation is not modelled: the four scored rooms are independent
single-zone systems sharing one population.

`tests/test_plant_physics.py` checks the update: its steady state equals the mass balance, the
result does not depend on the update interval, a single step matches a numerical solution of the
ODE, and the end state matches Peng & Jimenez's Eq. S6.

## Validation

The plant was compared with two open datasets that measure CO₂, airflow and head counts, with the
simulator's defaults and nothing fitted:

| Dataset | Rooms | Data | Error in occupied periods |
|---|---|---|---|
| Aalto laboratory office (Mikala, Xu & Huotari 2026; Zenodo 18299691) | 1, 21.9 m³, up to 4 people | supply airflow and head count each minute; 52 stretches, 7,507 occupied minutes | RMSE 98 ppm; bias −38 ppm, −8 % of the mean excess over outdoor air |
| Aalborg offices (Melgaard et al. 2024; Zenodo 10673763) | 6, 55–102 m³ | airflow from a damper calibration, camera head counts, every 5 min; 2,052 stretches, 2,690 occupied hours | RMSE 78 ppm; bias +9 ppm, +7 % of the mean excess |

ArchABM's original event-mean update, run per minute on the Aalto data, had an RMSE of 284 ppm
and a bias of −53 %.

```bash
simventurebench fetch-data --validation     # the two datasets (~90 MB), checked by SHA-256
simventurebench run validate-aalto          # -> results/validation_aalto/summary.json
simventurebench run validate-aalborg        # -> results/validation_aalborg/summary.json
```

Tables S1 and S2 of the Supplementary Material are built from the two summaries.
