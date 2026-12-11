import numpy as np

# sklearn metrics
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    mean_absolute_percentage_error,
)

# sktime forecasting metrics
default_evaluation_metrics = [
    "mse",
    "rmse",
    "mae",
    "r2",
    "mape",
    "wql",
    "rmsle",
    "smape",
    "wape",
]


def weighted_quantile_loss(true_val, prediction, quantile=0.5):
    return 2 * np.mean(
            np.nansum(np.abs((true_val - prediction) * ((true_val <= prediction) - quantile)), axis=0)
            / np.nansum(np.abs(true_val))
        )


def symmetric_mean_absolute_percentage_error(true_val, prediction):
    return np.mean(2 * (np.abs(true_val - prediction) / (np.abs(true_val) + np.abs(prediction))))

def mean_squared_log_error(true_val, prediction):
    y_true = np.clip(true_val, a_min=0.0, a_max=None)
    y_pred = np.clip(prediction, a_min=0.0, a_max=None)

    return np.sqrt(np.power(np.log1p(y_pred) - np.log1p(y_true), 2).mean())

def weighted_absolute_percentage_error(true_val, prediction):
    return np.abs((true_val - prediction)).sum() / np.abs(true_val).sum()


def evaluate_model(
    true_val,
    prediction,
    selected_metrics=None,
    multioutput=None,
    classification_average="binary",
):

    assert true_val.shape == prediction.shape

    # flatten if 3D
    if len(true_val.shape) == 3:
        true_val = true_val.reshape(-1, true_val.shape[-1])
        prediction = prediction.reshape(-1, true_val.shape[-1])

    if selected_metrics is None:
        selected_metrics = default_evaluation_metrics

    eval_metrics = {}

    def calculate_metric(metric_name):
        if metric_name == "mse":
            return (
                mean_squared_error(true_val, prediction)
                if multioutput is None
                else mean_squared_error(true_val, prediction, multioutput=multioutput)
            )
        elif metric_name == "rmse":
            mse = (
                mean_squared_error(true_val, prediction)
                if multioutput is None
                else mean_squared_error(true_val, prediction, multioutput=multioutput)
            )
            return np.sqrt(mse)
        elif metric_name == "mae":
            return (
                mean_absolute_error(true_val, prediction)
                if multioutput is None
                else mean_absolute_error(true_val, prediction, multioutput=multioutput)
            )
        elif metric_name == "r2":
            if len(true_val) < 2:
                print(
                    "Warning: R² score is not well-defined with less than two samples. Skipping R² calculation."
                )
                return None
            return (
                r2_score(true_val, prediction)
                if multioutput is None
                else r2_score(true_val, prediction, multioutput=multioutput)
            )
        elif metric_name == "mape":
            return (
                mean_absolute_percentage_error(true_val, prediction)
                if multioutput is None
                else mean_absolute_percentage_error(
                    true_val, prediction, multioutput=multioutput
                )
            )
        elif metric_name == "wql":
            return weighted_quantile_loss(true_val, prediction, quantile=0.5)
        elif metric_name == "rmsle":
            msle = mean_squared_log_error(true_val, prediction)
            return np.sqrt(msle)
        elif metric_name == "smape":
            return symmetric_mean_absolute_percentage_error(true_val, prediction)
        elif metric_name == "wape":
            return weighted_absolute_percentage_error(true_val, prediction)
        else:
            raise ValueError(f"Unknown metric: {metric_name}")

    for metric in selected_metrics:
        eval_metrics[metric] = calculate_metric(metric)

    for metric, value in eval_metrics.items():
        if value is None:
            continue
        if multioutput:
            print(f"{metric.upper()}: {value}")
        else:
            print(f"{metric.upper()}: {value:.4f}")

    return eval_metrics
