"""
Calibration: from spot position (pixel) to distance (mm), at the reference
temperature.

Three ways, from naive to what I'd actually use:

  linear         d = a*p + b. Doesn't work, the curve is 1/x shaped.
  physics        1/d = a*p + c, straight from x = f*b/d. Two parameters.
  physics+poly   physics model plus a cubic correction of what's left over
                 (mostly lens distortion). Six parameters in total.
"""
from dataclasses import dataclass
import numpy as np

FULL_SCALE_MM = 250.0  # measuring range 50..300 mm


@dataclass
class Calibration:
    kind: str
    coef: np.ndarray
    corr: np.ndarray | None = None

    def distance(self, pixel):
        p = np.asarray(pixel, dtype=float)
        if self.kind == "linear":
            return np.polyval(self.coef, p)
        d = 1.0 / np.polyval(self.coef, p)
        if self.corr is not None:
            d = d + np.polyval(self.corr, p)
        return d

    def sensitivity(self, pixel, h=0.01):
        """mm per pixel at this pixel position (to turn pixel noise into mm)."""
        p = np.asarray(pixel, dtype=float)
        return np.abs(self.distance(p + h) - self.distance(p - h)) / (2 * h)


def fit(pixel, distance_mm, kind="physics+poly", poly_deg=3):
    p = np.asarray(pixel, dtype=float)
    d = np.asarray(distance_mm, dtype=float)
    if kind == "linear":
        return Calibration(kind, np.polyfit(p, d, 1))
    # an error in 1/d is about err_mm / d^2, so weight by d^2 to minimise error in mm
    coef = np.polyfit(p, 1.0 / d, 1, w=d**2)
    if kind == "physics":
        return Calibration(kind, coef)
    resid = d - 1.0 / np.polyval(coef, p)
    return Calibration(kind, coef, np.polyfit(p, resid, poly_deg))


def linearity_error(cal: Calibration, pixel, distance_mm):
    """Largest deviation from the true distance, in mm and in % of full scale."""
    err = cal.distance(pixel) - np.asarray(distance_mm, dtype=float)
    worst = float(np.nanmax(np.abs(err)))
    return worst, 100.0 * worst / FULL_SCALE_MM
