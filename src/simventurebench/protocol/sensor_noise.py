"""Sensor-noise hook for robustness ablations.

Models an imperfect CO2 sensor: the *controller* reads a noisy measurement while
the plant continues to evolve from the true concentration. Nothing about the
simulation changes -- only what the controller is allowed to see.

ASHRAE 2025 p.8 reports Kabirikopaei & Lau (2020) finding CO2 sensor accuracy to
be *"the dominant factor in determining the overall uncertainty"* of a DCV
system, which is why this is a named ablation rather than a curiosity. Our LLM
arms read these numbers as text in a prompt, so the result may be differential
across arms in a way it cannot be for a PID.

.. warning::
   The generator here is private on purpose. Drawing from the global
   :mod:`random` module would consume draws that archABM's occupancy generator
   expects, desynchronising the seeded day sequence and silently destroying the
   paired design (see :mod:`simventurebench.protocol.seeds`). Never replace this with ``random`` or
   with the global ``numpy.random`` functions.

Usage in a runner::

    sensor = NoisySensor(sigma_ppm=SENSOR_SIGMA)   # 0.0 -> exactly the old behaviour

    while not sim.day_complete:
        obs = sensor.read(sim.co2)                 # what the controller sees
        vent = {r: ctrl[r](obs[r], dt=TIMESTEP) for r in ROOMS}
        sim.step(vent)                             # plant still runs on the truth
        logger.record(sim.day, sim.time_of_day, sim.co2, vent, sim.people)

Note that the logger records ``sim.co2``, the true concentration, so KPIs score
what actually happened in the room rather than what the sensor claimed.
"""
from __future__ import annotations

import numpy as np

#: Noise levels swept in the sensor-noise runs [ppm]. 0 is the nominal (noiseless) arm.
#: The non-zero levels bracket commodity NDIR sensor specifications.
SENSOR_SIGMA_LEVELS: tuple[float, ...] = (0.0, 25.0, 75.0, 105.0)

#: Seed for the noise stream. Fixed so a noise level is reproducible, and
#: distinct from the occupancy seeds so the two streams never coincide.
NOISE_SEED: int = 90210

#: Seed for the noise on the day's readings that a nightly LLM step is shown (the
#: reflector of LLM-Loop, the tuner, the reviser of LLM-Meta), drawn per room in room
#: order after the day, so it does not depend on which worker runs first.
NIGHTLY_NOISE_SEED: int = NOISE_SEED + 1


class NoisySensor:
    """Additive Gaussian noise on the controller's CO2 observation.

    Args:
        sigma_ppm: Standard deviation of the measurement error [ppm]. ``0.0``
            (the default) returns the true readings unchanged, so an unmodified
            run is bit-identical to one that never used this class.
        seed: Seed for this sensor's private generator.

    Attributes:
        sigma_ppm: The configured noise level.
    """

    def __init__(self, sigma_ppm: float = 0.0, seed: int = NOISE_SEED) -> None:
        if sigma_ppm < 0.0:
            raise ValueError(f"sigma_ppm must be non-negative, got {sigma_ppm}")
        self.sigma_ppm = float(sigma_ppm)
        self._rng = np.random.default_rng(seed)

    def read(self, co2: dict[int, float]) -> dict[int, float]:
        """Return the controller's view of the current CO2 readings.

        Args:
            co2: True concentrations per room [ppm], as ``sim.co2``.

        Returns:
            A new dict of observed concentrations, clipped at zero. The input is
            never mutated. With ``sigma_ppm == 0`` the values are returned
            unchanged and no random numbers are drawn.
        """
        if self.sigma_ppm == 0.0:
            return dict(co2)
        noise = self._rng.normal(0.0, self.sigma_ppm, size=len(co2))
        return {r: max(0.0, v + n) for (r, v), n in zip(co2.items(), noise)}
