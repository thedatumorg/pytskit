"""Forecasters return finite values in the scale of the input data."""

import numpy as np
import pandas as pd
import pytest

from pytskit import forecasting

SEQ_LEN, PRED_LEN = 48, 12
LEVELS = {("a", "x"): 1000.0, ("a", "y"): 2000.0, ("b", "x"): -3000.0, ("b", "y"): -6000.0}


def make_data(ids, columns):
    """Daily pattern with amplitude 20 around a level that is different for each series and column."""
    rng = np.random.default_rng(0)
    t = np.arange(300)
    frames = []
    for sid in ids:
        data = {"id": sid, "date": pd.date_range("2024-01-01", periods=len(t), freq="h")}
        for column in columns:
            data[column] = LEVELS[sid, column] + 20 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1, len(t))
        frames.append(pd.DataFrame(data))
    return pd.concat(frames, ignore_index=True)


def make_model(name, n_features, **kwargs):
    config = {"model": name, "num_epochs": 1, "batch_size": 32, "learning_rate": 0.001}
    config.update(kwargs.pop("model_config", {}))
    return forecasting.create_forecaster(
        name,
        seq_len=SEQ_LEN,
        pred_len=PRED_LEN,
        num_features=n_features,
        device="cpu",
        model_config=config,
        dataset_config={"frequency": "h", "num_features": n_features},
        **kwargs,
    )


def check_scale(pred, ids, columns):
    for sid in ids:
        rows = pred[pred["id"] == sid]
        assert len(rows) == PRED_LEN
        for column in columns:
            assert abs(rows[column].mean() - LEVELS[sid, column]) < 60, (sid, column)


DLINEAR = {
    "task_name": "long_term_forecast",
    "d_ff": 32,
    "e_layers": 2,
    "d_layers": 1,
    "factor": 3,
    "moving_avg": 25,
}


@pytest.mark.parametrize(
    "name, config",
    [
        ("dlinear", DLINEAR),
        ("lstm", {"hidden_size": 16, "num_layers": 1, "num_fc_layers": 1}),
        ("cyclenet", {"model_type": "mlp", "d_model": 16, "use_revin": True}),
    ],
)
def test_deep_models_predict_in_original_scale(name, config):
    ids, columns = ["a", "b"], ["y", "x"]  # columns are not in alphabetical order on purpose
    data = make_data(ids, columns)
    model = make_model(name, 2, model_config=config)
    assert model.fit(data) is model
    check_scale(model.predict(data), ids, columns)


@pytest.mark.parametrize("norm", [False, True])
def test_machine_learning_models_predict_in_original_scale(norm):
    ids = ["a", "b"]
    data = make_data(ids, ["x"])
    model = make_model("Ridge", 1)
    model.fit(data, norm=norm)
    check_scale(model.predict(data), ids, ["x"])


@pytest.mark.parametrize(
    "name, config",
    [("ARIMA", {"order": [1, 1, 1]}), ("Theta", {"period": 12}), ("NaiveSeasonal", {"K": 24})],
)
def test_statistical_models_predict_in_original_scale(name, config):
    data = make_data(["a"], ["x"])
    model = make_model(name, 1, model_config=config)
    model.fit(data)
    check_scale(model.predict(data), ["a"], ["x"])


@pytest.mark.parametrize("inverse", [False, True])
def test_rolling_predict_scale(inverse):
    """Rolling evaluation stays normalized unless inverse=True, and both outputs have the same scale."""
    data = make_data(["a", "b"], ["x"])
    model = make_model("dlinear", 1, model_config=DLINEAR, inverse=inverse)
    model.fit(data)
    pred, true = model.rolling_predict(data, return_type="array")
    assert pred.shape == true.shape
    limit = 60 if inverse else 5
    assert np.abs(pred - true).max() < limit
    assert (np.abs(true).max() > 900) == inverse


def test_predict_after_rolling_predict():
    data = make_data(["a"], ["x"])
    model = make_model("dlinear", 1, model_config=DLINEAR)
    model.fit(data)
    before = model.predict(data, return_type="array")
    model.rolling_predict(data, norm=False)
    assert np.allclose(before, model.predict(data, return_type="array"))
