from random import randrange
from simpy import Environment

from simventurebench.sim.archabm.database import Database
from simventurebench.sim.archabm.parameters import Parameters
from simventurebench.sim.archabm.snapshot_place import SnapshotPlace


class Place:
    """Place primitive"""

    id: int = -1

    def __init__(self, env: Environment, db: Database, params: Parameters) -> None:
        self.next()
        self.id = Place.id

        self.env = env
        self.db = db
        self.params = params

        self.people = []
        self.num_people = 0
        self.infective_people = 0

        self.CO2_baseline = self.db.model.params.CO2_background
        self.CO2_level = self.CO2_baseline
        self.quanta_level = 0.0
        self.temperature = self.db.model.params.temperature
        self.relative_humidity = self.db.model.params.relative_humidity

        self.elapsed = 0.0
        self.last_updated = 0.0

        self.events = self.get_events()
        self.event = None
        self.snapshot = SnapshotPlace()

    @classmethod
    def reset(cls) -> None:
        """Resets :class:`~archABM.place.Place` ID."""
        Place.id = -1

    @staticmethod
    def next() -> None:
        """Increments one unit the :class:`~archABM.place.Place` ID."""
        Place.id += 1

    def get_events(self) -> None:
        """Yields the corresponding :class:`~archABM.event_model.EventModel`

        Returns:
            EventModel: place's type of activity
        """
        events = []
        for e in self.db.events:
            if e.params.activity in self.params.activity:
                events.append(e)
        return events

    def add_person(self, person, event):
        """Add person to place

        Prior to the inclusion of the person, the ``air quality`` of the place is updated. 
        Then, the number of people in the place is incremented by one unit, 
        and the number of infective people is updated in case the entering person's status is ``infective``.
        Finally, a ``snapshot`` is taken and saved into the simulation history.

        Args:
            person (Person): person to be added
        """
        # update air quality
        self.update_air(event)

        # add to list
        self.people.append(person)
        self.num_people += 1
        self.infective_people += person.status

        # save snapshot
        self.save_snapshot()

    def remove_person(self, person) -> None:
        """Remove person from place

        Prior to the exclusion of the person, the ``air quality`` of the place is updated. 
        Then, the number of people in the place is decremented by one unit, 
        and the number of infective people is updated in case the leaving person's status is ``infective``.
        Finally, a ``snapshot`` is taken and saved into the simulation history.

        Args:
            person (Person): person to be removed
        """
        # update air quality
        self.update_air()

        # remove from list
        self.people.remove(person)
        self.num_people -= 1
        self.infective_people -= person.status

        # save snapshot
        self.save_snapshot()

    def update_place(self):
        """Update place air quality

        Updates the ``air quality`` of the place and saves a ``snapshot`` into the simulation history.
        """
        # update air quality
        if self.params.name == 'time' and self.db.options.params.Per_min:
            self.last_updated = self.env.now
            self.save_snapshot()
            for place in sorted(self.db.places, key=lambda x: x.id):
                if place.params.name != 'time':
                    # place.event = self.event
                    if place.event is None:
                        place.update_air(self.event)
                        place.save_snapshot()
                    elif place.event.model.params.shared:
                        ret = place.event.model.params.activity
                        place.event.model.params.activity = 'minute'
                        place.update_air()
                        if self.db.options.params.ignore_low:
                            if place.CO2_level > place.CO2_baseline + 1:
                                place.save_snapshot()
                        else:
                            place.save_snapshot()
                        place.event.model.params.activity = ret

        else:
            self.update_air()
            if self.db.options.params.ignore_low:
                if self.CO2_level > self.CO2_baseline + 1:
                    self.save_snapshot()
            else:
                self.save_snapshot()
        # save snapshot
        

    def update_air(self, event=None) -> None:
        """Air quality update

        This method updates the air quality based on the selected :class:`~archABM.aerosol_model.AerosolModel`.

        The infection risk is also computed by the aerosol model, 
        and is transferred to every person in the room.
        
        """
        elapsed = self.env.now - self.last_updated
        if event is None:
            event = self.event
        good = any(event.model.params.activity == e.params.activity for e in self.events)
        if not good and event.model.params.activity != 'minute':
            raise ValueError(
                f"place {self.params.name!r} does not host activity {event.model.params.activity!r} "
                f"(hosts {[e.params.activity for e in self.events]})"
            )
        # Places without a volume (the 'home' and per-minute 'time' pseudo-places) have
        # no air to update. This used to be a bare `except: pass` around the whole update,
        # which also hid any real failure in a room and froze its CO2 without a trace.
        # Measured before removing it (2026-09-16): over 100 seeded days it swallowed only
        # 45 TypeErrors, all from the 'time' place.
        has_volume = self.params.area is not None and self.params.height is not None
        if event.model.params.shared and elapsed > 0 and has_volume:
            inputs = Parameters(
                {
                    "room_area": self.params.area,
                    "room_height": self.params.height,
                    "room_ventilation_rate": self.params.ventilation,
                    "recirculated_flow_rate": self.params.recirculated_flow_rate,
                    "mask_efficiency": event.model.params.mask_efficiency,
                    "event_duration": elapsed / 60,
                    "num_people": self.num_people,
                    "infective_people": self.infective_people,
                    "CO2_level": self.CO2_level,
                    "quanta_level": self.quanta_level,
                    "temperature": self.temperature,
                    "relative_humidity": self.relative_humidity
                }
            )
            CO2_level, quanta_inhaled, quanta_level, temperature, relative_humidity = self.db.model.get_risk(inputs)

            # update place
            self.CO2_level = CO2_level
            self.quanta_level = quanta_level
            self.temperature = temperature
            self.relative_humidity = relative_humidity

            # self.elapsed += elapsed
            # self.infection_risk_avg += elapsed * (infection_risk - self.infection_risk_avg) / self.elapsed
            # self.infection_risk_cum += infection_risk

            # update people # TODO: review if we need to update the risk of infected people as well
            for p in self.people:
                p.update(elapsed, quanta_inhaled, CO2_level)

        self.last_updated = self.env.now
        self.event = event

    def people_attending(self) -> int:
        """Number of people attending a collective event

        .. note::
            If the place is full, this method yields ``0`` people.

        Returns:
            int: number of people
        """
        if self.full():
            return 0
        return randrange(int(self.params.capacity - self.num_people))

    def full(self) -> bool:
        """Checks whether the place is full ``num_people < capacity``

        Returns:
            bool: place is full
        """
        return self.params.capacity == self.num_people

    def save_snapshot(self) -> None:
        """Saves state snapshot on :class:`~archABM.snapshot_place.SnapshotPlace`"""
        self.snapshot.set("run", self.db.run)
        self.snapshot.set("time", self.env.now, 0)
        self.snapshot.set("place", self.id)
        self.snapshot.set("activity", self.event.model.params.activity)
        self.snapshot.set("num_people", self.num_people)
        # self.snapshot.set("infective_people", self.infective_people)
        self.snapshot.set("CO2_level", self.CO2_level, 2)
        # self.snapshot.set("quanta_level", self.quanta_level, 6)
        # self.snapshot.set("temperature", self.temperature, 2)
        # self.snapshot.set("relative_humidity", self.relative_humidity, 2)
        self.db.results.write_place(self.snapshot)
