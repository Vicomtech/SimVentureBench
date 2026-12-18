# Changelog

Notable changes to SimVentureBench. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-18

First public release, with the paper submitted to Energy and Buildings.

- A Python library to score a CO₂-based ventilation controller on a simulated office:
  `run`, `compare` and `Scenario`, with per-step and overnight controller interfaces.
- The paper's eight baselines and the occupancy-aware reference, with their shipped data:
  PID-PerRoom's gains, MPC-Forecast's occupancy profiles and RL-PPO's ten policies.
- A Gymnasium environment, `SimVentureBench/Ventilation-v0`, to train reinforcement-learning
  controllers.
- The simulator: a modified copy of ArchABM that steps each minute
  ([docs/simulator.md](docs/simulator.md)).
- A command line: `evaluate` scores a controller from a Python file; `fetch-data`,
  `reproduce`, `rerun` and `verify` rebuild the paper.
- Every table, figure and report of the paper rebuilds byte for byte from the data deposit
  ([doi:10.5281/zenodo.25202702](https://doi.org/10.5281/zenodo.25202702)), and the 197 deterministic runs re-run byte for byte.
