"""Regression tests for the CO2 plant: physics, published models, engine integration.

Written after the 2026-09-16 plant defect (see docs/simulator.md): the
plant wrote Peng & Jimenez's event-AVERAGE CO2 back as the room state and computed
generation at 0 C, and every earlier validation compared the plant with a copy of
itself. These tests therefore check against *independent* references only: a
numerical ODE solver, the steady-state mass balance, and values published by
Peng & Jimenez (2021) and Pistochini et al. (2023).

Run from the repo root::

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path


import numpy as np  # noqa: E402
from install_groups import needs  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402

from simventurebench.sim.archabm.aerosol_model_colorado import AerosolModelColorado  # noqa: E402
from simventurebench.sim.archabm.parameters import Parameters  # noqa: E402
from simventurebench.controllers.classical_controllers import VentilationResetController  # noqa: E402
from simventurebench.controllers.clairvoyant import ideal_total_ach, step_co2  # noqa: E402
from simventurebench.protocol.building import ROOM_DESIGN  # noqa: E402
from simventurebench.protocol.config import ROOMS  # noqa: E402
from simventurebench.protocol.seeds import seed_day  # noqa: E402
from simventurebench.sim.simulator import BuildingSimulator  # noqa: E402
from simventurebench.protocol.ventilation import (  # noqa: E402
    CO2_OUTDOOR_PPM,
    CO2_PER_PERSON_LS,
    NATURAL_VENT_ACH,
)

BACKGROUND_PPM = 415.0
ROOM_HEIGHT_M = 2.7
#: One ppm in a millionth of a ppm: the plant is a closed-form solution, so agreement
#: with an accurate ODE solve should be limited only by the solver tolerance.
EXACT_PPM = 1e-6


def make_model(pressure_atm: float = 0.95, emission_l_s: float = 0.005) -> AerosolModelColorado:
    """A plant instance with the production parameters unless overridden."""
    return AerosolModelColorado(Parameters({
        "pressure": pressure_atm,
        "CO2_background": BACKGROUND_PPM,
        "CO2_emission_person": emission_l_s,
    }))


def plant_step(model, co2, people, total_ach, volume_m3, hours, temperature_c=20.0):
    """One call of archABM's get_risk; returns (co2, temperature, relative_humidity)."""
    co2_out, _, _, temperature, humidity = model.get_risk(Parameters({
        "room_area": volume_m3 / ROOM_HEIGHT_M, "room_height": ROOM_HEIGHT_M,
        "room_ventilation_rate": total_ach, "recirculated_flow_rate": 0.0,
        "mask_efficiency": 0.0, "event_duration": hours, "num_people": people,
        "infective_people": 0, "CO2_level": co2, "quanta_level": 0.0,
        "temperature": temperature_c, "relative_humidity": 50.0,
    }))
    return co2_out, temperature, humidity


def generation_m3_h(model, people, temperature_c=20.0):
    """Ideal-gas CO2 generation [m3/h] as archABM defines it (rate given at 273.15 K, 1 atm)."""
    p = model.params
    return p.CO2_emission_person * people / p.pressure * (273.15 + temperature_c) / 273.15 * 3.6


def ode_reference(co2, gen_m3_h, total_ach, volume_m3, hours):
    """Well-mixed box model dC/dt = G/V*1e6 - lambda*(C - C_bg), solved numerically."""
    rhs = lambda _t, c: [gen_m3_h / volume_m3 * 1e6 - total_ach * (c[0] - BACKGROUND_PPM)]
    sol = solve_ivp(rhs, (0.0, hours), [co2], method="DOP853", rtol=1e-13, atol=1e-10)
    return sol.y[0, -1]


class TestBoxModelSolution(unittest.TestCase):
    """archABM's get_risk against physics that does not share its code."""

    def test_single_step_matches_numerical_ode(self):
        model = make_model()
        for total_ach in (0.35, 1.35, 4.35, 40.0):
            for hours in (1 / 60, 10 / 60, 1.0, 8.0):
                for people in (0, 3, 61):
                    for co2 in (300.0, 415.0, 1500.0):
                        with self.subTest(ach=total_ach, h=hours, n=people, c0=co2):
                            got, _, _ = plant_step(model, co2, people, total_ach, 43.2, hours)
                            want = ode_reference(co2, generation_m3_h(model, people), total_ach, 43.2, hours)
                            self.assertAlmostEqual(got, want, delta=EXACT_PPM)

    def test_result_independent_of_update_interval(self):
        # A correct state update composes exactly; the defective one depended on the interval.
        model = make_model()
        for total_ach in (0.35, 4.35):
            one, _, _ = plant_step(model, 900.0, 5, total_ach, 178.2, 4.0)
            for n in (4, 240, 14400):
                co2 = 900.0
                for _ in range(n):
                    co2, _, _ = plant_step(model, co2, 5, total_ach, 178.2, 4.0 / n)
                with self.subTest(ach=total_ach, n=n):
                    self.assertAlmostEqual(co2, one, delta=1e-6)

    def test_steady_state_equals_mass_balance(self):
        model = make_model()
        for total_ach in (0.35, 1.35, 4.35):
            co2 = BACKGROUND_PPM
            for _ in range(60 * 200):  # 200 h of 1-min updates: >= 70 time constants
                co2, _, _ = plant_step(model, co2, 3, total_ach, 43.2, 1 / 60)
            want = BACKGROUND_PPM + generation_m3_h(model, 3) / (total_ach * 43.2) * 1e6
            with self.subTest(ach=total_ach):
                self.assertAlmostEqual(co2, want, delta=1e-6)

    def test_empty_room_relaxes_to_background_from_both_sides(self):
        model = make_model()
        for start in (300.0, 2000.0):
            co2, _, _ = plant_step(model, start, 0, 1.0, 43.2, 30.0)
            with self.subTest(start=start):
                self.assertAlmostEqual(co2, BACKGROUND_PPM, delta=1e-6)

    def test_temperature_and_humidity_pass_through(self):
        _, temperature, humidity = plant_step(make_model(), 700.0, 3, 1.0, 43.2, 1 / 60, temperature_c=20.0)
        self.assertEqual(temperature, 20.0)
        self.assertEqual(humidity, 50.0)

    def test_generation_constant_matches_plant(self):
        # 0.005 L/s at 273.15 K and 1 atm -> 20 C, 0.95 atm (ideal gas); = 20.33 L/h.
        model = make_model()
        self.assertAlmostEqual(generation_m3_h(model, 1) / 3.6, CO2_PER_PERSON_LS, delta=1e-15)
        self.assertAlmostEqual(CO2_PER_PERSON_LS * 3600, 20.335, delta=0.001)


#: Peng & Jimenez (2021) SI Tables S2 and S4: (case, N, V m3, E_p,CO2 m3/h, lambda0 1/h, D h,
#: reported average excess CO2 ppm). Inputs are printed to 3-4 significant figures.
PENG_JIMENEZ_CASES = (
    ("S2 infectious instructor", 10, 142, 0.0203, 3.0, 0.833, 302),
    ("S2 physical education", 10, 142, 0.0732, 3.0, 0.833, 1089),
    ("S2 double duration", 10, 142, 0.0203, 3.0, 1.667, 383),
    ("S2 double ventilation", 10, 142, 0.0203, 6.0, 0.833, 191),
    ("S4 choir", 61, 810, 0.0370, 0.7, 2.5, 2102),
    ("S4 subway", 35, 150, 0.0285, 5.7, 0.333, 645),
    ("S4 supermarket", 75, 2040, 0.0275, 3.0, 8.0, 322),
    ("S4 stadium", 31000, 255000, 0.0248, 40.0, 1.5, 74),
)


class TestPublishedModels(unittest.TestCase):
    """The plant reproduces the published box models it is built from."""

    def _peng_trajectory(self, n, volume, emission, ventilation, duration, steps=2000):
        # pressure 1 atm and 0 C make archABM's gas correction the identity, so the
        # plant generates exactly N * E_p,CO2 as Peng & Jimenez specify.
        model = make_model(pressure_atm=1.0, emission_l_s=emission / 3.6)
        co2, trace = BACKGROUND_PPM, [0.0]
        for _ in range(steps):
            co2, _, _ = plant_step(model, co2, n, ventilation, volume, duration / steps, temperature_c=0.0)
            trace.append(co2 - BACKGROUND_PPM)
        return trace

    def test_end_state_is_peng_jimenez_eq_s6(self):
        for case, n, volume, emission, ventilation, duration, _ in PENG_JIMENEZ_CASES:
            trace = self._peng_trajectory(n, volume, emission, ventilation, duration)
            want = n * emission / (ventilation * volume) * (1 - math.exp(-ventilation * duration)) * 1e6
            with self.subTest(case=case):
                self.assertAlmostEqual(trace[-1], want, delta=1e-6)

    def test_time_average_reproduces_peng_jimenez_tables(self):
        # Eq. S8 is the AVERAGE of the plant's trajectory -- not its state. Simpson over
        # the exact trajectory must give their formula, and their tables to rounding.
        for case, n, volume, emission, ventilation, duration, reported in PENG_JIMENEZ_CASES:
            trace = self._peng_trajectory(n, volume, emission, ventilation, duration)
            h = 1.0 / (len(trace) - 1)
            simpson = h / 3 * (trace[0] + trace[-1] + 4 * sum(trace[1:-1:2]) + 2 * sum(trace[2:-1:2]))
            eq_s8 = n * emission / volume * (
                1 / ventilation - (1 - math.exp(-ventilation * duration)) / (ventilation ** 2 * duration)) * 1e6
            with self.subTest(case=case):
                self.assertAlmostEqual(simpson, eq_s8, delta=1e-4)
                # Rounded inputs: allow 1 % of the value, at least 1 ppm.
                self.assertAlmostEqual(eq_s8, reported, delta=max(1.0, 0.01 * reported))

    def test_pistochini_steady_state_ventilation(self):
        # Pistochini Table 1 / Fig. 4: medium density step, 9.24 mL/s generation, setpoint
        # 600 ppm above outdoor, chamber 5.2 m2 x 2.4 m. Mass balance gives 15.4 L/s
        # (his Fig. 4: "adjusts to 15 L/s"); the plant must hold 600 ppm there.
        volume, generation_l_s, delta_ppm = 5.2 * 2.4, 9.24e-3, 600.0
        flow_l_s = generation_l_s / (delta_ppm * 1e-6)
        self.assertAlmostEqual(flow_l_s, 15.4, delta=0.01)
        model = make_model(pressure_atm=1.0, emission_l_s=generation_l_s)
        co2, _, _ = plant_step(model, BACKGROUND_PPM + delta_ppm, 1, flow_l_s * 3.6 / volume, volume, 6.0, temperature_c=0.0)
        self.assertAlmostEqual(co2 - BACKGROUND_PPM, delta_ppm, delta=1e-6)

    def test_pistochini_explicit_euler_converges_to_plant(self):
        # His Eq. 3 is explicit Euler of the same ODE at dt = 10 s. Over his 6-h step
        # profile at constant 15.4 L/s, Euler must converge to the plant at first order.
        volume, generation_l_s, flow_l_s = 5.2 * 2.4, 9.24e-3, 15.4
        occupied = lambda t_h: any(a <= t_h < b for a, b in ((0.5, 2.0), (2.25, 3.75), (4.25, 5.75)))
        model = make_model(pressure_atm=1.0, emission_l_s=generation_l_s)
        total_ach = flow_l_s * 3.6 / volume

        plant, co2 = [], BACKGROUND_PPM
        for minute in range(375):
            co2, _, _ = plant_step(model, co2, 1 if occupied(minute / 60) else 0, total_ach, volume, 1 / 60, 0.0)
            plant.append(co2)

        def euler_max_error(dt_s):
            c, err, per_min = BACKGROUND_PPM, 0.0, round(60 / dt_s)
            for minute in range(375):
                gen = generation_l_s if occupied(minute / 60) else 0.0
                for _ in range(per_min):
                    c += dt_s / volume * (flow_l_s / 1000 * (BACKGROUND_PPM - c) + gen / 1000 * 1e6)
                err = max(err, abs(c - plant[minute]))
            return err

        coarse, fine = euler_max_error(10.0), euler_max_error(1.0)
        self.assertLess(fine, 1.0)
        self.assertAlmostEqual(coarse / fine, 10.0, delta=0.5)


class TestModelSideConsistency(unittest.TestCase):
    """Every component that models the plant uses the same physics as the plant."""

    def test_clairvoyant_step_equals_plant(self):
        model = make_model()
        for total_ach in (0.35, 2.35, 4.35):
            for people in (0, 1.54, 24):
                got = step_co2(812.0, people, total_ach, 178.2, 10 / 60)
                want, _, _ = plant_step(model, 812.0, people, total_ach, 178.2, 10 / 60)
                with self.subTest(ach=total_ach, n=people):
                    self.assertAlmostEqual(got, want, delta=1e-9)

    def test_clairvoyant_ideal_lands_on_target(self):
        total = ideal_total_ach(690.0, 2, 43.2, 10 / 60, co2_target=700.0)
        self.assertLess(NATURAL_VENT_ACH, total)
        self.assertAlmostEqual(step_co2(690.0, 2, total, 43.2, 10 / 60), 700.0, delta=1e-6)

    @needs("mpc")
    def test_mpc_rhs_equals_plant_derivative(self):
        from simventurebench.controllers.mpc_controller import MPCController
        # The right-hand side is evaluated at an explicit occupancy, so the forecast's
        # content is irrelevant and the test needs no data deposit.
        ctrl = MPCController(room_id=6, volume=43.2, occ_profile=np.zeros(1440),
                             co2_setpoint=700.0, comfort_penalty=100.0, vent_limits=(0.0, 4.0),
                             n_horizon=4, t_step=10)
        rhs_ppm_per_min = float(ctrl._mpc.model._rhs_fun(900.0, 2.0, [], 3.0, [], []))
        total_ach = 2.0 + NATURAL_VENT_ACH
        physical = (3 * CO2_PER_PERSON_LS * 3.6 / 43.2 * 1e6 - total_ach * (900.0 - CO2_OUTDOOR_PPM)) / 60
        self.assertAlmostEqual(rhs_ppm_per_min, physical, delta=1e-9)

    def test_ventilation_reset_recovers_occupancy_at_steady_state(self):
        ctrl = VentilationResetController(room_id=9)
        total_ach, people = 2.35, 11
        ctrl._last_total_ach = total_ach
        steady = CO2_OUTDOOR_PPM + people * CO2_PER_PERSON_LS * 3.6 / (total_ach * ctrl.design.volume_m3) * 1e6
        self.assertAlmostEqual(ctrl.estimate_occupancy(steady), people, delta=1e-9)

    def test_room_table_matches_simulator_rooms(self):
        # ROOM_DESIGN keys rooms by their position in the building file; the simulator by
        # ArchABM's place ID. They must name the same room, or every volume is misread.
        sim = BuildingSimulator(rooms=list(ROOM_DESIGN))
        sim.reset()
        self.assertEqual({room: design.volume_m3 for room, design in ROOM_DESIGN.items()}, sim.volume)


class TestEngineIntegration(unittest.TestCase):
    """The real archABM engine, driven through BuildingSimulator over a seeded day."""

    @classmethod
    def setUpClass(cls):
        cls.calls, cls.set_log, cls.read_lags, cls.temperatures = cls._instrumented_day()

    @staticmethod
    def _alternating_policy(step_index, in_working_hours):
        # A different rate every step, so any mis-timed application is visible.
        return (0.25 if step_index % 2 else 3.0) if in_working_hours else 0.0

    @classmethod
    def _instrumented_day(cls):
        seed_day(0)
        sim = BuildingSimulator(rooms=ROOMS, timestep=10)
        sim.reset()
        env = sim._simulation.env
        calls = {room: [] for room in ROOMS}
        for room in ROOMS:
            place = sim._place(room)
            original = place.update_air

            def recorded(event=None, place=place, original=original, room=room):
                start, rate, before = place.last_updated, place.params.ventilation, place.CO2_level
                original(event)
                calls[room].append((start, env.now, rate, before, place.CO2_level))
            place.update_air = recorded

        set_log = {room: [] for room in ROOMS}
        read_lags, temperatures, step_index = set(), set(), 0
        while not sim.day_complete:
            rate = cls._alternating_policy(step_index, sim.in_working_hours)
            for room in ROOMS:
                set_log[room].append((sim.time_of_day, rate + NATURAL_VENT_ACH))
            sim.step({room: rate for room in ROOMS})
            step_index += 1
            for room in ROOMS:
                read_lags.add(sim.time_of_day - sim._place(room).last_updated)
                temperatures.add(sim._place(room).temperature)
        return calls, set_log, read_lags, temperatures

    def _intervals(self, room):
        return [(start, end, rate) for start, end, rate, _, _ in self.calls[room] if end > start]

    def test_every_minute_integrated_exactly_once(self):
        for room in ROOMS:
            intervals = sorted(self._intervals(room))
            with self.subTest(room=room):
                self.assertEqual(intervals[0][0], 0.0)
                self.assertEqual(intervals[-1][1], 1440.0)
                for (_, end, _), (start, _, _) in zip(intervals, intervals[1:]):
                    self.assertEqual(end, start)

    def test_state_chains_between_updates(self):
        for room in ROOMS:
            records = self.calls[room]
            with self.subTest(room=room):
                for previous, current in zip(records, records[1:]):
                    self.assertAlmostEqual(current[3], previous[4], delta=1e-12)

    def test_ventilation_applies_to_the_interval_after_it_is_set(self):
        for room in ROOMS:
            with self.subTest(room=room):
                for start, end, rate in self._intervals(room):
                    in_force = [value for set_at, value in self.set_log[room] if set_at < end][-1]
                    self.assertAlmostEqual(rate, in_force, delta=1e-12, msg=f"interval ({start}, {end}]")

    def test_controller_reads_current_state(self):
        self.assertEqual(self.read_lags, {0.0})

    def test_room_temperature_stays_configured(self):
        self.assertEqual(self.temperatures, {20.0})

    def test_occupancy_does_not_depend_on_ventilation(self):
        # The paired design needs agents that ignore CO2: two opposite policies, same seed.
        people = []
        for rate in (0.0, 4.0):
            seed_day(0)
            sim = BuildingSimulator(rooms=ROOMS, timestep=10)
            sim.reset()
            trace = []
            while not sim.day_complete:
                sim.step({room: rate for room in ROOMS})
                trace.append(tuple(sim.people[room] for room in ROOMS))
            people.append(trace)
        self.assertEqual(people[0], people[1])

    def test_room_update_failure_propagates(self):
        # place.update_air used to wrap the update in a bare `except: pass`, which froze a
        # room's CO2 silently on any error. A failure in a real room must now surface.
        sim = BuildingSimulator(rooms=ROOMS, timestep=10)
        sim.reset()

        def failing_plant(_inputs):
            raise RuntimeError("plant failure")
        sim._simulation.db.model.get_risk = failing_plant
        with self.assertRaises(RuntimeError):
            while not sim.day_complete:
                sim.step({room: 1.0 for room in ROOMS})

    def test_places_without_volume_never_reach_the_plant(self):
        # The per-minute 'time' place has no area or height but hosts a shared event, so it
        # reaches update_air (45 times in 100 seeded days). It must be skipped explicitly,
        # not fail inside get_risk and be swallowed. Driven directly: seeds rarely hit it.
        sim = BuildingSimulator(rooms=ROOMS, timestep=10)
        sim.reset()
        while sim.time_of_day < 600:
            sim.step({room: 1.0 for room in ROOMS})
        clock = next(place for place in sim._simulation.db.places if place.params.name == "time")
        self.assertTrue(clock.event.model.params.shared)
        volumeless = []
        original = sim._simulation.db.model.get_risk

        def checked(inputs):
            if inputs.room_area is None or inputs.room_height is None:
                volumeless.append(inputs)
            return original(inputs)
        sim._simulation.db.model.get_risk = checked
        clock.last_updated -= 5  # pretend 5 minutes have elapsed since its last update
        clock.update_air()
        self.assertEqual(volumeless, [])
        self.assertEqual(clock.last_updated, sim._simulation.env.now)

    def test_forced_occupancy_matches_piecewise_exact_solution(self):
        room, rate = 6, 2.0
        schedule = {480: 1.54, 507: 0.0, 533: 6.0, 611: 2.19}
        sim = BuildingSimulator(rooms=[room], timestep=1)
        sim.reset()
        place = sim._place(room)
        place.params.allow = False
        env = sim._simulation.env

        def forcer():
            for at, count in sorted(schedule.items()):
                yield env.timeout(at - env.now)
                place.update_air()
                place.num_people = count
        env.process(forcer())

        expected = CO2_OUTDOOR_PPM
        while sim.time_of_day < 720:
            minute = sim.time_of_day
            people = ([count for at, count in sorted(schedule.items()) if at <= minute] or [0.0])[-1]
            sim.step({room: rate})
            expected = step_co2(expected, people, rate + NATURAL_VENT_ACH, sim.volume[room], 1 / 60)
            with self.subTest(minute=minute):
                self.assertAlmostEqual(sim.co2[room], expected, delta=1e-9)


if __name__ == "__main__":
    unittest.main()
