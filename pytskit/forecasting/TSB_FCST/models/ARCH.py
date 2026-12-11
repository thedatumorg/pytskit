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
# Changes: adapt arch for pipeline compatibility.

from typing import Optional
from .GARCH import GARCH
import numpy as np
from .util.statsforecast_utils import ConformalIntervals

class ARCH(GARCH):
    r"""Autoregressive Conditional Heteroskedasticity (ARCH) model (q=0)."""

    def __init__(
        self,
        p: int = 1,
        alias: str = "ARCH",
        prediction_intervals: Optional[ConformalIntervals] = None,
        mean_strategy: str = "zero",
    ):
        self.p = p
        self.alias = alias
        self.prediction_intervals = prediction_intervals
        self.mean_strategy = mean_strategy
        super().__init__(p, q=0, alias=alias)

    def fit(self, y: np.ndarray):
        y = np.asarray(y, dtype=float).ravel()
        if y.size < max(1, self.p + 1):
            raise ValueError(f"Not enough observations for ARCH(p={self.p}). Got {y.size}.")
        self._y_last = y.copy()
        self._y2_last = (y[-self.p:] ** 2) if self.p > 0 else np.array([], dtype=float)
        super().fit(y)
        return self

    def _point_mean_forecast(self, x: np.ndarray, h: int) -> np.ndarray:
        """Point forecast for the ARCH mean process."""
        if self.mean_strategy == "zero":
            return np.zeros(h, dtype=float)
        elif self.mean_strategy == "last":
            val = float(x[-1]) if x.size else 0.0
            return np.full(h, val, dtype=float)
        elif self.mean_strategy == "avg":
            val = float(np.mean(x)) if x.size else 0.0
            return np.full(h, val, dtype=float)
        else:
            return np.zeros(h, dtype=float)

    def forecast(self, x_seq: np.ndarray, h: int) -> np.ndarray:
        """
        Return an h-length 1D numpy array for point forecasts (mean of the process).
        This matches the pipeline expectation without touching the base class.
        """
        x = np.asarray(x_seq, dtype=float).ravel()
        if h <= 0:
            return np.array([], dtype=float)
        mean_path = self._point_mean_forecast(x, h)
        return np.asarray(mean_path, dtype=float).reshape(-1)
