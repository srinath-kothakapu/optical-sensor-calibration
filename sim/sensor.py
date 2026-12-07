"""
Simulated laser triangulation distance sensor.

How the real thing works: a laser spot hits the target, a lens images the spot
onto a line sensor (CMOS line, 1024 pixels). The closer the target, the further
the spot lands from the optical axis. Spot position x on the line sensor:

    x = f * b / d          (f = focal length, b = baseline laser-to-lens, d = distance)

So the sensor doesn't output a distance, it outputs a pixel position. Turning
that into millimetres is what calibration is for.

What makes it less ideal, and what this model includes:
  - lens distortion (small, grows towards the edge of the line sensor)
  - temperature: the housing expands (baseline grows) and the spot drifts on
    the line sensor (laser diode / mount), with a small quadratic part
  - extraneous light: raises the background, so the centroid gets noisier and
    is pulled a little towards the middle of the line sensor
  - target objects: dark targets give little signal (more noise, and below a
    threshold no valid reading at all), shiny metal adds speckle
  - noise on every single sample

The numbers are made up but in a realistic range for a small triangulation
sensor with a 50-300 mm measuring range.
"""
from dataclasses import dataclass
import numpy as np

REF_TEMP_C = 25.0

# target objects: reflectivity and speckle (px, random but fixed per position)
TARGETS = {
    "white": {"reflectivity": 0.90, "speckle_px": 0.00},
    "grey": {"reflectivity": 0.18, "speckle_px": 0.00},
    "black": {"reflectivity": 0.05, "speckle_px": 0.00},
    "metal": {"reflectivity": 0.60, "speckle_px": 0.25},
}


@dataclass
class SensorParams:
    focal_mm: float = 16.0
    baseline_mm: float = 40.0
    pitch_mm: float = 0.014          # pixel pitch of the line sensor
    n_pixels: int = 1024
    offset_px: float = 10.0          # where x = 0 lands (assembly tolerance)
    distortion_k: float = 0.012      # radial distortion, relative at sensor edge
    housing_alpha: float = 23e-6     # aluminium, 1/K
    drift_px_per_k: float = 0.020    # spot drift on the line sensor
    drift_px_per_k2: float = 0.0004  # ... and its quadratic part
    noise_px: float = 0.03           # centroid noise at full signal, per sample
    ambient_bias_px_per_klux: float = 0.004
    min_amplitude: float = 0.002     # below this the sensor reports "no signal" (after auto exposure)


class TriangulationSensor:
    def __init__(self, params: SensorParams | None = None, seed: int = 0):
        self.p = params or SensorParams()
        self.rng = np.random.default_rng(seed)
        self._speckle = {}

    def ideal_pixel(self, distance_mm, temp_c=REF_TEMP_C):
        """Spot position in pixels, no noise. Works on arrays too."""
        p = self.p
        dt = np.asarray(temp_c, dtype=float) - REF_TEMP_C
        baseline = p.baseline_mm * (1.0 + p.housing_alpha * dt)
        x = p.focal_mm * baseline / np.asarray(distance_mm, dtype=float)
        x_max = p.n_pixels * p.pitch_mm
        x = x * (1.0 + p.distortion_k * (x / x_max) ** 2)
        drift = p.drift_px_per_k * dt + p.drift_px_per_k2 * dt**2
        return x / p.pitch_mm + p.offset_px + drift

    def amplitude(self, distance_mm, target="white"):
        """Received signal, 1.0 = white target at 50 mm. Falls with distance squared."""
        r = TARGETS[target]["reflectivity"]
        return min(1.0, r / 0.9 * (50.0 / distance_mm) ** 2)

    def read(self, distance_mm, temp_c=REF_TEMP_C, target="white", ambient_klux=0.0, n_samples=20):
        """
        One reading as the sensor would report it: mean and standard deviation
        of n_samples spot positions, plus the signal amplitude.
        Returns (mean_px, std_px, amplitude) or (nan, nan, amplitude) without signal.
        """
        p = self.p
        amp = self.amplitude(distance_mm, target)
        # extraneous light eats into the usable signal
        usable = amp / (1.0 + ambient_klux / 30.0)
        if usable < p.min_amplitude:
            return float("nan"), float("nan"), amp

        px = self.ideal_pixel(distance_mm, temp_c)
        centre = p.n_pixels / 2
        px += p.ambient_bias_px_per_klux * ambient_klux * np.sign(centre - px)

        speckle = TARGETS[target]["speckle_px"]
        if speckle:
            key = (target, round(float(distance_mm), 1))
            if key not in self._speckle:
                self._speckle[key] = self.rng.normal(0.0, speckle)
            px += self._speckle[key]

        sigma = p.noise_px / np.sqrt(usable) * (1.0 + ambient_klux / 20.0)
        samples = px + self.rng.normal(0.0, sigma, n_samples)
        return float(samples.mean()), float(samples.std(ddof=1)), amp
