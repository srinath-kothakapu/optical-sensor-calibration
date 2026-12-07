"""
Temperature drift compensation.

After calibrating at 25 degC the sensor is off at other temperatures. The job
here is to predict that error from what the sensor knows in the field: its own
(uncompensated) distance and its internal temperature. Not the true distance,
that's only known on the bench.

Models compared:

  none              no compensation
  offset per K      one coefficient: error = k * dT
  physics-informed  linear regression on a few terms that follow from the
                    optics: a spot drift dp shows up as roughly dp * d^2 in mm,
                    and the housing expansion as dT * d
  gradient boosting scikit-learn GradientBoostingRegressor on (distance, T)
  neural network    scikit-learn MLPRegressor, two small hidden layers

Each model is trained on some climate chamber temperatures and tested on
temperatures it has never seen (see analyze.py).
"""
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sim import REF_TEMP_C


def physics_features(d_mm, temp_c):
    dt = np.asarray(temp_c, dtype=float) - REF_TEMP_C
    d = np.asarray(d_mm, dtype=float) / 100.0  # keep the numbers near 1
    return np.column_stack([dt, dt * d, dt * d**2, dt**2 * d**2])


def raw_features(d_mm, temp_c):
    return np.column_stack([np.asarray(d_mm, dtype=float), np.asarray(temp_c, dtype=float)])


class DriftModel:
    def __init__(self, name):
        self.name = name
        if name == "none":
            self.model = None
        elif name == "offset per K":
            self.model, self.feat = LinearRegression(fit_intercept=False), lambda d, t: (np.asarray(t) - REF_TEMP_C).reshape(-1, 1)
        elif name == "physics-informed":
            self.model, self.feat = LinearRegression(fit_intercept=False), physics_features
        elif name == "gradient boosting":
            self.model, self.feat = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=0), raw_features
        elif name == "neural network":
            self.model = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(16, 16), max_iter=5000, random_state=0))
            self.feat = raw_features
        else:
            raise ValueError(name)

    def fit(self, d_mm, temp_c, error_mm):
        if self.model is not None:
            self.model.fit(self.feat(d_mm, temp_c), error_mm)
        return self

    def predict(self, d_mm, temp_c):
        if self.model is None:
            return np.zeros(len(np.atleast_1d(d_mm)))
        return self.model.predict(self.feat(d_mm, temp_c))

    def compensate(self, d_mm, temp_c):
        return np.asarray(d_mm, dtype=float) - self.predict(d_mm, temp_c)

    @property
    def n_parameters(self):
        """How much would have to go into the sensor firmware."""
        if self.model is None:
            return 0
        if isinstance(self.model, LinearRegression):
            return int(np.size(self.model.coef_))
        if isinstance(self.model, GradientBoostingRegressor):
            return int(sum(t[0].tree_.node_count for t in self.model.estimators_))
        mlp = self.model[-1]
        return int(sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_))


MODELS = ["none", "offset per K", "physics-informed", "gradient boosting", "neural network"]
