"""A few fast models of each task run from start to end on small synthetic data."""

import numpy as np
import pytest

from pytskit import anomaly_detection, classification, clustering, distance, transform
from pytskit.utils import find_length_rank

N_CLASSES = 2


@pytest.fixture(scope="module")
def labelled():
    """Two classes of series with different frequencies: (n_samples, 1 channel, 60 points)."""
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 60)
    y = np.arange(40) % N_CLASSES
    X = np.sin(2 * np.pi * (2 + 4 * y[:, None]) * t) + rng.normal(0, 0.1, (40, 60))
    return X[:, None, :], y


@pytest.mark.parametrize(
    "name, params",
    [
        ("SupportVectorClassifier", {"C": 1, "class_weight": "balanced"}),
        ("RocketClassifier", {"n_kernels": 200, "random_state": 0}),
        ("Ridge", {}),
    ],
)
def test_classification(labelled, name, params):
    X, y = labelled
    model = getattr(classification, name)(**params)
    model.fit(X[:30], y[:30])
    assert np.mean(model.predict(X[30:]) == y[30:]) >= 0.9


@pytest.mark.parametrize("name", ["KmeansCluster", "KMedoidsCluster", "KShapeCluster"])
def test_clustering(labelled, name):
    X, _ = labelled
    model = getattr(clustering, name)(n_clusters=N_CLASSES)
    model.fit(X)
    labels = np.asarray(model.predict(X))
    assert labels.shape == (len(X),)
    assert set(labels) <= set(range(N_CLASSES))


@pytest.mark.parametrize("name", ["IForest", "LOF", "PCA"])
def test_anomaly_detection(name):
    rng = np.random.default_rng(0)
    X = np.sin(np.arange(600) / 8)[:, None] + rng.normal(0, 0.05, (600, 1))
    X[400:410] += 5
    model = getattr(anomaly_detection, name)(slidingWindow=find_length_rank(X, rank=1))
    model.fit(X)
    score = np.ravel(model.decision_function(X))
    assert score.shape == (600,)
    assert 350 <= np.argmax(score) <= 460


def test_anomaly_metrics():
    label = np.zeros(300, dtype=int)
    label[100:110] = 1
    metrics = anomaly_detection.get_metrics(label.astype(float), label, slidingWindow=10)
    assert metrics["AUC-ROC"] == pytest.approx(1.0)


@pytest.mark.parametrize("name", ["l2_measure", "dtw_d_measure", "sbd_d_measure"])
def test_distance(name):
    X = np.random.default_rng(0).normal(size=(4, 1, 30))
    D = np.asarray(getattr(distance, name)(X, X))
    assert D.shape == (4, 4)
    assert np.allclose(np.diag(D), 0, atol=1e-6)
    assert np.all(D[~np.eye(4, dtype=bool)] > 0)


def test_dtw_lower_bound():
    rng = np.random.default_rng(0)
    X, Y = rng.normal(size=(6, 1, 30)), rng.normal(size=(5, 1, 30))
    assert np.all(distance.lb_keogh_measure(X, Y) <= distance.dtw_d_measure(X, Y) + 1e-9)


def test_minmax_normalizer(labelled):
    X, _ = labelled
    normalizer, scaled = transform.create_normalizer("minmax", X)
    assert scaled.shape == X.shape
    assert scaled.min() >= -1e-9 and scaled.max() <= 1 + 1e-9
