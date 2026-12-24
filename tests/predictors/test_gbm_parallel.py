"""Fitting the quantile regressors in parallel must not change a single prediction."""
import numpy as np

from pronoia.predictors.gbm import GBMCategorical, GBMLatency

rng = np.random.default_rng(3)
X = rng.normal(size=(300, 6))
signal = X[:, 0].copy()
X[rng.random(X.shape) < 0.1] = np.nan
y = np.exp(0.5 * signal.clip(-3, 3) + rng.normal(0, 0.3, 300))
groups = ["a" if v > 0 else "b" for v in rng.normal(size=300)]
LEVELS = np.linspace(0.05, 0.95, 7)


def test_parallel_quantile_fits_give_identical_predictions():
    serial = GBMLatency(LEVELS, max_iter=30).fit(X, y, groups, None)
    parallel = GBMLatency(LEVELS, max_iter=30, n_jobs=4).fit(X, y, groups, None)
    np.testing.assert_array_equal(serial.predict_quantiles(X, groups), parallel.predict_quantiles(X, groups))


def test_the_classifier_accepts_the_same_settings():
    labels = ["normal" if v > 0 else "degraded" for v in X[:, 1]]
    GBMCategorical(max_iter=10, n_jobs=4).fit(X, labels, groups, None)
