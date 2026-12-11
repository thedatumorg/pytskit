import os

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def create_directory(path):
    """Create `path` and its parents; nothing happens if it already exists."""
    os.makedirs(path, exist_ok=True)


def compute_classification_metrics(y_true, y_pred):
    """Return a one-row table with accuracy and macro precision, recall and F1."""
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro")
    return pd.DataFrame(
        {
            "acc": [accuracy_score(y_true, y_pred)],
            "precision": [precision],
            "recall": [recall],
            "f1": [f1],
        }
    )


def resample_length(X,len_resample=None):
    if len_resample is None:
        max_len = X.shape[2]
    else:
        max_len = len_resample
    tmp = []
    for i in range(len(X)):
        _x = X[i,:]

        _y = []
        for y in _x:
            if np.isnan(y).any():
                y = resample_poly(y[~np.isnan(y)],max_len,len(y[~np.isnan(y)]))
            _y.append(y)
        tmp.append(_y)
    X_transform = np.array(tmp)
    return X_transform


def fill_nontrailing_missing(X):
    tmp = []
    for i in range(len(X)):
        _x = X[i,:]

        _y = []
        for y in _x:
            if np.isnan(y).any():
                #y_end = np.isnan(y).nonzero().max()
                y_series = pd.Series(y)
                #y_series = y_series.interpolate(method='linear',limit_direction='both')
                y_series = y_series.ffill()
                y_series = y_series.bfill()
                y = np.array(np.transpose(y_series))
            _y.append(y)
        tmp.append(_y)
    X_transform = np.array(tmp)
    return X_transform
