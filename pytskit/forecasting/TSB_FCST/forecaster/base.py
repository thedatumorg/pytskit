from typing import Callable, Dict, Type, Any, Optional, Tuple, Union
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

_REGISTRY: Dict[str, type] = {}
_ALIASES: Dict[str, str] = {}

def _canon(name: str) -> str:
    """canonicalize: lowercase and remove '-', '_', and spaces"""
    s = name.strip().lower()
    return s.replace("-", "").replace("_", "").replace(" ", "")

def register(name: str, *aliases: str) -> Callable[[type], type]:
    def _decorator(cls: type) -> type:
        key = _canon(name)
        if key in _REGISTRY:
            raise ValueError(f"Duplicate model name: {name}")
        _REGISTRY[key] = cls
        # record alias -> canonical key
        for a in aliases:
            _ALIASES[_canon(a)] = key
        # also map the canonical spelling to itself (helps debugging)
        _ALIASES[key] = key
        return cls
    return _decorator

def get_model_cls(model_name: str) -> type:
    key = _canon(model_name)
    # resolve alias to canonical registry key
    key = _ALIASES.get(key, key)
    try:
        return _REGISTRY[key]
    except KeyError:
        avail = ", ".join(sorted(_REGISTRY.keys()))
        raise ValueError(f"Unknown model: {model_name}. Available (canonical): {avail}")



class BaseForecaster(ABC):
    """
    Abstract base class for all forecasters (DL or statistical).

    Expected dataframe format:
        id | date | data | cols
    """

    def __init__(self, **kwargs):
        self.config = kwargs

    # -------------------------
    # required methods
    # -------------------------
    @abstractmethod
    def fit(self, data_df: pd.DataFrame, val_ratio: float = 0.25, norm: bool = True) -> None:
        """
        Train the model using per-ID time series with optional normalization and validation split.
        """
        raise NotImplementedError 

    @abstractmethod
    def predict(self, context_df: pd.DataFrame, return_type: str = "dataframe") -> pd.DataFrame:
        """
        Predict a single future window for each ID using the latest context.
        Predictions are always in the original scale of ``context_df``.

        Returns
        -------
        pd.DataFrame or np.ndarray
        """
        raise NotImplementedError
    
    @abstractmethod
    def rolling_predict(
        self,
        data_df: pd.DataFrame,
        rolling_strategy=None,
        norm: Optional[bool] = None,
        return_type: str = "array"
    ) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Multi-step rolling forecast across all windows in each series.

        ``norm=None`` keeps the normalization used in ``fit``. Predictions and true values are
        returned in the same scale: the normalized one, or the original one if ``inverse=True``.
        
        Returns
        -------
        pd.DataFrame or np.ndarray
        """

        raise NotImplementedError

    # -------------------------
    # optional helpers
    # -------------------------
    def _resolve_rolling_norm(self, norm):
        """``norm`` of rolling_predict(); None means the setting used in fit()."""
        return getattr(self, "norm", False) if norm is None else norm

    def _series_scaler(self, sid):
        """Scaler fitted in fit() for this series. None for a new series: it gets its own scaler."""
        return getattr(self, "scalers", {}).get(sid)

    def _inverse_scale(self, values, ids):
        """Map windows of shape (n_windows, horizon, n_features) back to the original scale of their series."""
        values = np.array(values, dtype=np.float64)
        ids = np.asarray(ids)
        for sid, scaler in self._test_scalers.items():
            mask = ids == sid
            if scaler is None or not mask.any():
                continue
            block = values[mask]
            if block.shape[-1] != scaler.n_features_in_:
                raise ValueError(
                    f"The model returned {block.shape[-1]} features, but the data has {scaler.n_features_in_}."
                )
            values[mask] = scaler.inverse_transform(block.reshape(-1, block.shape[-1])).reshape(block.shape)
        return values

    def get_config(self) -> Dict[str, Any]:
        """Return model configuration dictionary."""
        pass

    def set_config(self, **kwargs) -> None:
        """Update config dynamically."""
        pass
