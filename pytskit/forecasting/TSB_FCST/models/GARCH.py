# This file includes adapted code from the StatsForecast project
# (https://github.com/Nixtla/statsforecast), licensed under the Apache License, Version 2.0.
#
# Copyright 2022 Nixtla
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Modifications copyright 2025 Teo
# Changes: adapt garch for pipeline compatibility.

__all__ = ['garch_model', 'garch_forecast']

from typing import List, Optional
import numpy as np
from scipy.optimize import minimize
from .util.statsforecast_utils import _TS, ConformalIntervals, _add_fitted_pi, _calculate_sigma, _ensure_float, _quantiles

def garch_sigma2(x0, x, p, q):

    w = x0[0]
    alpha = x0[1 : (p + 1)]
    beta = x0[(p + 1) :]

    sigma2 = np.full((len(x),), np.nan)
    sigma2[0] = np.var(x)  # sigma2 can be initialized with the unconditional variance

    for k in range(max(p, q), len(x)):
        psum = np.flip(alpha) * (x[k - p : k] ** 2)
        psum = np.nansum(psum)
        if q != 0:
            qsum = np.flip(beta) * (sigma2[k - q : k])
            qsum = np.nansum(qsum)
            sigma2[k] = w + psum + qsum
        else:
            sigma2[k] = w + psum

    return sigma2

def garch_cons(x0):
    # Constraints for GARCH model
    # alpha+beta < 1
    return 1 - (x0[1:].sum())

def garch_loglik(x0, x, p, q):

    sigma2 = garch_sigma2(x0, x, p, q)
    z = x - np.nanmean(x)
    loglik = 0

    for k in range(max(p, q), len(z)):
        if sigma2[k] == 0:
            sigma2[k] = 1e-10
        loglik = loglik - 0.5 * (
            np.log(2 * np.pi) + np.log(sigma2[k]) + (z[k] ** 2) / sigma2[k]
        )

    return -loglik

def garch_model(x, p, q):

    np.random.seed(1)
    x0 = np.repeat(0.1, p + q + 1)
    bnds = ((0, None),) * len(x0)
    cons = {"type": "ineq", "fun": garch_cons}
    opt = minimize(
        garch_loglik, x0, args=(x, p, q), method="SLSQP", bounds=bnds, constraints=cons
    )

    coeff = opt.x
    sigma2 = garch_sigma2(coeff, x, p, q)
    fitted = np.full((len(x),), np.nan)

    for k in range(p, len(x)):
        error = np.random.normal(loc=0, scale=1)
        fitted[k] = error * np.sqrt(sigma2[k])

    res = {
        "p": p,
        "q": q,
        "coeff": coeff,
        "message": opt.message,
        "y_vals": x[-p:],
        "sigma2_vals": sigma2[-q:],
        "fitted": fitted,
    }

    return res

def garch_forecast(mod, h):

    np.random.seed(1)

    p = mod["p"]
    q = mod["q"]

    w = mod["coeff"][0]
    alpha = mod["coeff"][1 : (p + 1)]
    beta = mod["coeff"][(p + 1) :]

    y_vals = np.full((h + p,), np.nan)
    sigma2_vals = np.full((h + q,), np.nan)

    y_vals[0:p] = mod["y_vals"]

    if q != 0:
        sigma2_vals[0:q] = mod["sigma2_vals"]

    for k in range(0, h):
        error = np.random.normal(loc=0, scale=1)
        psum = np.flip(alpha) * (y_vals[k : p + k] ** 2)
        psum = np.nansum(psum)
        if q != 0:
            qsum = np.flip(beta) * (sigma2_vals[k : q + k])
            qsum = np.nansum(qsum)
            sigma2hat = w + psum + qsum
        else:
            sigma2hat = w + psum
        yhat = error * np.sqrt(sigma2hat)
        y_vals[p + k] = yhat
        sigma2_vals[q + k] = sigma2hat

    res = {"mean": y_vals[-h:], "sigma2": sigma2_vals[-h:], "fitted": mod["fitted"]}

    return res

class GARCH(_TS):
    r"""Generalized Autoregressive Conditional Heteroskedasticity (GARCH) model.

    A method for modeling time series that exhibit non-constant volatility over time.
    The GARCH model assumes that at time $t$, $y_t$ is given by:

    $$y_t = v_t \sigma_t$$

    with

    $$\sigma_t^2 = w + \sum_{i=1}^p a_i y_{t-i}^2 + \sum_{j=1}^q b_j \sigma_{t-j}^2$$.

    Here $v_t$ is a sequence of iid random variables with zero mean and unit variance.
    The coefficients $w$, $a_i$, $i=1,...,p$, and $b_j$, $j=1,...,q$ must satisfy the following conditions:

    1. $w > 0$ and $a_i, b_j \geq 0$ for all $i$ and $j$.
    2. $\sum_{k=1}^{max(p,q)} a_k + b_k < 1$. Here it is assumed that $a_i=0$ for $i>p$ and $b_j=0$ for $j>q$.

    The ARCH model is a particular case of the GARCH model when $q=0$.

    References
    ----------
    [Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. Econometrica: Journal of the econometric society, 987-1007.](http://www.econ.uiuc.edu/~econ508/Papers/engle82.pdf)

    [Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. Journal of econometrics, 31(3), 307-327.](https://citeseerx.ist.psu.edu/document?repid=rep1&type=pdf&doi=7da8bfa5295375c1141d797e80065a599153c19d)

    [James D. Hamilton. Time Series Analysis Princeton University Press, Princeton, New Jersey, 1st Edition, 1994.](https://press.princeton.edu/books/hardcover/9780691042893/time-series-analysis)

    Parameters
    ----------
    p : int
        Number of lagged versions of the series.
    q: int
        Number of lagged versions of the volatility.
    alias : str
        Custom name of the model.
    prediction_intervals : Optional[ConformalIntervals]
        Information to compute conformal prediction intervals.
        By default, the model will compute the native prediction
        intervals.
    """

    def __init__(
        self,
        p: int = 1,
        q: int = 1,
        alias: str = "GARCH",
        prediction_intervals: Optional[ConformalIntervals] = None,
    ):
        self.p = p
        self.q = q
        if q != 0:
            self.alias = alias + "(" + str(p) + "," + str(q) + ")"
        else:
            self.alias = alias + "(" + str(p) + ")"
        self.prediction_intervals = prediction_intervals

    def fit(self, y: np.ndarray, X: Optional[np.ndarray] = None):
        r"""Fit GARCH model.

        Fit GARCH model to a time series (numpy array) `y`.

        Parameters
        ----------
        y : numpy.array
            Clean time series of shape (t, ).

        Returns
        -------
        self :
            GARCH model.
        """
        y = _ensure_float(y)
        self.model_ = garch_model(y, p=self.p, q=self.q)
        self.model_["actual_residuals"] = y - self.model_["fitted"]
        self._store_cs(y, X)
        return self

    def predict(
            self, h: int, X: Optional[np.ndarray] = None, level: Optional[List[int]] = None
        ):
        """Richer API: always returns dict (mean, sigma2, and optional PIs)."""
        fcst = garch_forecast(self.model_, h)
        res = {"mean": fcst["mean"], "sigma2": fcst["sigma2"]}
        if level is None:
            return res
        level = sorted(level)
        if self.prediction_intervals is not None:
            res = self._add_predict_conformal_intervals(res, level)
        else:
            quantiles = _quantiles(level)
            lo = res["mean"].reshape(-1, 1) - quantiles * res["sigma2"].reshape(-1, 1)
            hi = res["mean"].reshape(-1, 1) + quantiles * res["sigma2"].reshape(-1, 1)
            lo = lo[:, ::-1]
            lo = {f"lo-{l}": lo[:, i] for i, l in enumerate(reversed(level))}
            hi = {f"hi-{l}": hi[:, i] for i, l in enumerate(level)}
            res = {**res, **lo, **hi}
        return res

    def forecast(
        self,
        y: np.ndarray,
        h: int,
        X: Optional[np.ndarray] = None,
        X_future: Optional[np.ndarray] = None,
        level: Optional[List[int]] = None,
        fitted: bool = False,
    ):
        """
        Memory-efficient forecaster.
        **Pipeline-compatibility:** if `level is None` and not `fitted`,
        return a 1-D np.ndarray of length h (point forecasts only).
        Otherwise, return the full dict (mean, sigma2, and optional PIs).
        """
        y = _ensure_float(y)
        mod = garch_model(y, p=self.p, q=self.q)
        fcst = garch_forecast(mod, h)
        keys = ["mean", "sigma2"]
        if fitted:
            keys.append("fitted")
        res = {key: fcst[key] for key in keys}

        # Pipeline case → return just the point forecast as a 1-D array
        if level is None and not fitted:
            return np.asarray(res["mean"], dtype=float).reshape(-1)

        # Rich case → return dict with intervals
        level = sorted(level) if level is not None else None
        if level is not None:
            if self.prediction_intervals is not None:
                res = self._add_predict_conformal_intervals(res, level)
            else:
                quantiles = _quantiles(level)
                lo = res["mean"].reshape(-1, 1) - quantiles * res["sigma2"].reshape(-1, 1)
                hi = res["mean"].reshape(-1, 1) + quantiles * res["sigma2"].reshape(-1, 1)
                lo = lo[:, ::-1]
                lo = {f"lo-{l}": lo[:, i] for i, l in enumerate(reversed(level))}
                hi = {f"hi-{l}": hi[:, i] for i, l in enumerate(level)}
                res = {**res, **lo, **hi}
            if fitted:
                se = _calculate_sigma(y - mod["fitted"], len(y) - 1)
                res = _add_fitted_pi(res=res, se=se, level=level)
        return res