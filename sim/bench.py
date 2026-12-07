"""
The lab bench: a linear axis that moves the target, a climate chamber, a lamp
for extraneous light, and the sensor.

Everything goes through this class, so the measurement scripts don't care if
the bench is simulated or real. For real hardware you'd write a second class
with the same methods (move_axis would talk to the axis controller, the chamber
over its serial interface, read_sensor to the sensor) and nothing else changes.
"""
import numpy as np
from .sensor import TriangulationSensor, REF_TEMP_C


class SimulatedBench:
    AXIS_REPEATABILITY_MM = 0.005

    def __init__(self, seed: int = 1):
        self.sensor = TriangulationSensor(seed=seed)
        self.rng = np.random.default_rng(seed + 100)
        self.position_mm = 100.0
        self.chamber_c = REF_TEMP_C
        self.ambient_klux = 0.0
        self.target = "white"

    def move_axis(self, position_mm: float) -> float:
        """Moves the target. Returns the position the axis encoder reports."""
        self.position_mm = position_mm + self.rng.normal(0.0, self.AXIS_REPEATABILITY_MM)
        return position_mm

    def set_chamber_temperature(self, temp_c: float) -> None:
        # real chamber: set, then wait until sensor and housing have settled
        self.chamber_c = temp_c

    def set_ambient_light(self, klux: float) -> None:
        self.ambient_klux = klux

    def set_target(self, name: str) -> None:
        self.target = name

    def read_sensor(self, n_samples: int = 20):
        return self.sensor.read(self.position_mm, self.chamber_c, self.target,
                                self.ambient_klux, n_samples)
