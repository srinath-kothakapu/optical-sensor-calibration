import math
import numpy as np
import pandas as pd
import pytest

import measure
from calib import fit, linearity_error, DriftModel, MODELS
from sim import TriangulationSensor, SimulatedBench


@pytest.fixture(scope="module")
def sensor():
    return TriangulationSensor(seed=0)


# ---------------------------------------------------------------- sensor --

def test_spot_moves_towards_axis_when_target_moves_away(sensor):
    px = sensor.ideal_pixel(np.arange(50, 301, 10))
    assert np.all(np.diff(px) < 0)


def test_temperature_changes_the_reading(sensor):
    assert sensor.ideal_pixel(200, 50) != pytest.approx(sensor.ideal_pixel(200, 25), abs=0.1)


def test_dark_target_in_bright_light_gives_no_signal(sensor):
    px, std, amp = sensor.read(300, target="black", ambient_klux=50)
    assert math.isnan(px) and math.isnan(std) and amp > 0


def test_white_target_always_has_signal_in_range(sensor):
    for d in range(50, 301, 25):
        assert not math.isnan(sensor.read(d, target="white", ambient_klux=50)[0])


def test_same_seed_same_measurements():
    a = SimulatedBench(seed=3)
    b = SimulatedBench(seed=3)
    for d in (60, 150, 290):
        a.move_axis(d), b.move_axis(d)
        assert a.read_sensor() == b.read_sensor()


# ----------------------------------------------------------- calibration --

def test_physics_calibration_on_ideal_data_is_almost_exact(sensor):
    # fit on every 5 mm, check in between; the cubic correction itself leaves ~0.06 mm
    d = np.arange(50, 301, 5.0)
    cal = fit(sensor.ideal_pixel(d), d, "physics+poly")
    between = d[:-1] + 2.5
    worst_mm, _ = linearity_error(cal, sensor.ideal_pixel(between), between)
    assert worst_mm < 0.1


def test_straight_line_is_not_good_enough(sensor):
    d = np.arange(50, 301, 5.0)
    cal = fit(sensor.ideal_pixel(d), d, "linear")
    assert linearity_error(cal, sensor.ideal_pixel(d), d)[0] > 10


def test_sensitivity_grows_with_distance(sensor):
    d = np.arange(50, 301, 5.0)
    cal = fit(sensor.ideal_pixel(d), d)
    s = cal.sensitivity(sensor.ideal_pixel(np.array([60.0, 280.0])))
    assert 0 < s[0] < s[1]


# ----------------------------------------------------------------- drift --

@pytest.fixture(scope="module")
def drift_data(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    measure.main(seed=7, out=out)
    c = pd.read_csv(out / "calibration.csv")
    cal = fit(c.groupby("distance_mm").pixel.mean(), c.groupby("distance_mm").pixel.mean().index)
    t = pd.read_csv(out / "temperature.csv")
    t["d_hat"] = cal.distance(t.pixel)
    t["err"] = t.d_hat - t.distance_mm
    return t


def held_out_max_error(t, name, train, test):
    a, b = t[t.temp_c.isin(train)], t[t.temp_c.isin(test)]
    m = DriftModel(name).fit(a.d_hat, a.temp_c, a.err)
    return np.abs(m.compensate(b.d_hat, b.temp_c) - b.distance_mm).max()


def test_physics_informed_model_cuts_drift_on_unseen_temperatures(drift_data):
    before = held_out_max_error(drift_data, "none", [-10, 0, 20, 25, 30, 50], [10, 40])
    after = held_out_max_error(drift_data, "physics-informed", [-10, 0, 20, 25, 30, 50], [10, 40])
    assert after < before / 4


def test_physics_informed_model_also_works_beyond_training_range(drift_data):
    before = held_out_max_error(drift_data, "none", [-10, 0, 10, 20, 25, 30, 40], [50])
    after = held_out_max_error(drift_data, "physics-informed", [-10, 0, 10, 20, 25, 30, 40], [50])
    assert after < before / 4


@pytest.mark.parametrize("name", MODELS)
def test_every_model_trains_and_predicts(drift_data, name):
    m = DriftModel(name).fit(drift_data.d_hat, drift_data.temp_c, drift_data.err)
    assert m.predict(drift_data.d_hat, drift_data.temp_c).shape == (len(drift_data),)


def test_no_compensation_leaves_values_alone():
    m = DriftModel("none")
    assert np.array_equal(m.compensate([100.0, 200.0], [40, 40]), [100.0, 200.0])


def test_physics_model_is_small_enough_for_firmware(drift_data):
    m = DriftModel("physics-informed").fit(drift_data.d_hat, drift_data.temp_c, drift_data.err)
    assert m.n_parameters == 4


# -------------------------------------------------------------- pipeline --

def test_measurement_series_are_complete(tmp_path):
    measure.main(seed=1, out=tmp_path)
    sizes = {n: len(pd.read_csv(tmp_path / f"{n}.csv")) for n in ("calibration", "temperature", "ambient", "targets")}
    assert sizes == {"calibration": 306, "temperature": 208, "ambient": 88, "targets": 44}
