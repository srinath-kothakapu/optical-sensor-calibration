# Calibrating an optical distance sensor, with temperature drift compensation

I wanted to understand what happens between "the sensor sees a laser spot" and "the sensor outputs a distance in mm", and how temperature messes that up.
So I modelled a laser triangulation sensor, built a simulated lab bench around it, ran the kind of measurement series you'd run in a sensor lab, calibrated it, and compared ways to compensate the temperature drift, from one coefficient up to a neural network.

**Everything here is simulated.** I don't have a triangulation sensor or a climate chamber.
The bench code is written so the simulated parts could be swapped for real ones (more on that below), but the numbers in this README come from the model, not from real hardware.

![temperature drift before and after](docs/temperature_drift.png)

## The sensor model

A laser spot hits the target. A lens images it onto a line sensor with 1024 pixels.
The spot position follows `x = f · b / d`: the closer the target, the further the spot is from the optical axis.
So the raw output is a pixel position, and calibration turns it into millimetres.

On top of the ideal optics, `sim/sensor.py` adds the things that make a real sensor harder:

- **Lens distortion**, small, growing towards the edge of the line sensor.
- **Temperature**: the housing expands, and the spot drifts on the line sensor, with a small quadratic part.
- **Extraneous light**: more noise, and the spot centroid is pulled slightly towards the middle.
- **Target objects**: white, grey, black and shiny metal. Dark targets give less signal, and below a threshold there's no valid reading at all. Metal adds speckle.
- **Noise** on every sample. One reading is the mean of 20 samples.

## The measurement series

`measure.py` runs four series on the simulated bench (`sim/bench.py`: linear axis, climate chamber, lamp) and writes them to `data/`:

| Series | What changes | Readings |
|---|---|---|
| calibration | 50–300 mm every 5 mm, forward and backward, 3 runs, 25 °C | 306 |
| temperature | climate chamber at −10, 0, 10, 20, 25, 30, 40, 50 °C, every 10 mm | 208 |
| extraneous light | 0 / 5 / 20 / 50 klux, white and black target | 88 |
| target objects | white, grey, black, metal | 44 |

For a real bench, you'd write a second class with the same four methods: `move_axis`, `set_chamber_temperature`, `set_ambient_light`, `read_sensor`. The measurement and analysis code wouldn't change.

## Results

All numbers from `report.md`, which `analyze.py` writes.

**Calibration at 25 °C.** Fitted on runs 1 and 2, tested on run 3:

| Model | Max error | % of 250 mm |
|---|---|---|
| straight line | 80.3 mm | 32 % |
| physics model `1/d = a·p + c` | 0.35 mm | 0.14 % |
| physics model + cubic correction | **0.15 mm** | **0.06 %** |

The physics model gets most of the way with two numbers. The cubic correction takes care of the lens distortion.

![calibration](docs/calibration.png)

**Temperature drift.** Calibrated at 25 °C only, the error reaches 1.76 mm at 50 °C, at the far end of the range.
I compared five ways to predict and remove that error.
Each model was tested on chamber temperatures it had **not** seen in training:

| Model | Max error, unseen 10 / 40 °C | Max error, 50 °C (beyond training) | Parameters |
|---|---|---|---|
| none | 0.91 mm | 1.76 mm | 0 |
| offset per K | 0.70 mm | 1.46 mm | 1 |
| **physics-informed regression** | **0.10 mm** | **0.17 mm** | **4** |
| gradient boosting (scikit-learn) | 0.63 mm | 0.85 mm | ~4300 tree nodes |
| neural network (scikit-learn MLP) | 0.16 mm | 0.81 mm | 337 |

![drift models](docs/drift_models.png)

This was the most interesting part for me.
The neural network is fine between temperatures it has seen, but at 50 °C, outside its training range, it falls apart.
Gradient boosting can't interpolate between training temperatures at all: trees predict steps.
A linear regression on four terms that follow from the optics does best everywhere: a spot drift of Δp shows up as roughly Δp·d² in mm, and the housing expansion as ΔT·d.
It's also the only model that would fit in a sensor's firmware as it is.

So the ML models are useful here as a check ("is there anything left that a flexible model could find?"), not as the thing to ship.

**Target objects and extraneous light**

- **Black target:** no valid reading beyond 250 mm.
- **Black target with 50 klux of extraneous light:** only 5 of 11 positions give a reading.
- **Metal:** less noise than grey, but 0.53 mm of error from speckle. You only see that by looking at the error as well as the noise.

![targets and extraneous light](docs/targets_ambient.png)

## Run it

```
pip install -r requirements.txt
python measure.py      # measurement series -> data/*.csv
python analyze.py      # calibration, drift models, plots -> report.md, docs/
pytest                 # 18 tests
```

## Tests

`tests/test_calibration.py` checks:

- the sensor model behaves like the physics says it should
- calibration on noise-free data is accurate to better than 0.1 mm
- the physics-informed drift model cuts the error on unseen temperatures by at least 4×, inside and beyond the training range
- every model trains and predicts
- the measurement series always have the same size
- the same seed gives the same data

GitHub Actions runs the tests, the measurement series and the analysis on every push. It shows the report on the run page and keeps the plots and CSV files as an artifact.

## What I'd do with real hardware

- **Settling time.** Measure the real settling time in the climate chamber before each series. The simulation assumes the sensor is settled instantly.
- **More than one sensor.** Check whether one set of drift coefficients works for several sensors, or whether each one needs its own.
- **Real background light.** Replace the extraneous light model with measurements under different lamps. Sunlight and LED light don't behave the same.
