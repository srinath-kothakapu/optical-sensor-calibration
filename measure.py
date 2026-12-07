"""
Runs the measurement series on the bench and writes one CSV per series to data/.

  calibration  white target, 25 degC, no extraneous light, 50-300 mm every 5 mm,
               forward and backward, 3 times
  temperature  white target, climate chamber -10..50 degC, every 10 mm
  ambient      white and black target, 0/5/20/50 klux, every 25 mm
  targets      white, grey, black, metal, 25 degC, every 25 mm

usage: python measure.py [--seed N]
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sim import SimulatedBench

DATA = Path(__file__).parent / "data"
TEMPS_C = [-10, 0, 10, 20, 25, 30, 40, 50]


def take(bench, rows, series, **extra):
    px, std, amp = bench.read_sensor()
    rows.append({"series": series, "distance_mm": extra.pop("distance_mm"),
                 "temp_c": bench.chamber_c, "target": bench.target,
                 "ambient_klux": bench.ambient_klux,
                 "pixel": px, "pixel_std": std, "amplitude": amp, **extra})


def calibration_series(bench):
    rows = []
    up = np.arange(50, 301, 5)
    for run in range(3):
        for direction, positions in (("fwd", up), ("bwd", up[::-1])):
            for d in positions:
                take(bench, rows, "calibration", distance_mm=bench.move_axis(d),
                     run=run, direction=direction)
    return rows


def temperature_series(bench):
    rows = []
    for t in TEMPS_C:
        bench.set_chamber_temperature(t)
        for d in np.arange(50, 301, 10):
            take(bench, rows, "temperature", distance_mm=bench.move_axis(d))
    bench.set_chamber_temperature(25)
    return rows


def ambient_series(bench):
    rows = []
    for target in ("white", "black"):
        bench.set_target(target)
        for klux in (0, 5, 20, 50):
            bench.set_ambient_light(klux)
            for d in np.arange(50, 301, 25):
                take(bench, rows, "ambient", distance_mm=bench.move_axis(d))
    bench.set_ambient_light(0)
    bench.set_target("white")
    return rows


def target_series(bench):
    rows = []
    for target in ("white", "grey", "black", "metal"):
        bench.set_target(target)
        for d in np.arange(50, 301, 25):
            take(bench, rows, "targets", distance_mm=bench.move_axis(d))
    bench.set_target("white")
    return rows


def main(seed=1, out=DATA):
    out.mkdir(exist_ok=True)
    bench = SimulatedBench(seed=seed)
    for name, fn in (("calibration", calibration_series), ("temperature", temperature_series),
                     ("ambient", ambient_series), ("targets", target_series)):
        df = pd.DataFrame(fn(bench))
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"{name:12s} {len(df):4d} readings, {df['pixel'].isna().sum()} without signal")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    main(ap.parse_args().seed)
