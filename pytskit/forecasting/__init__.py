"""
pytskit.forecasting
Top-level namespace for all forecasting models.
"""

import importlib
import pkgutil

# ---------------------------------------------------------------------
# 1. Import registry + factory
# ---------------------------------------------------------------------

# registry is named _REGISTRY in base.py
from .TSB_FCST.forecaster.base import (
    _REGISTRY as REGISTRY,
    get_model_cls,
    register,
    BaseForecaster
)

from .TSB_FCST.forecaster.factory import create_forecaster
from .TSB_FCST.evaluate.eval_function import evaluate_model

__all__ = ["get_model_cls", "create_forecaster", "BaseForecaster"]

# ---------------------------------------------------------------------
# 2. Dynamically import ALL submodules under TSB_FCST/forecaster/
#    This ensures every @register decorator executes.
# ---------------------------------------------------------------------

import pytskit.forecasting.TSB_FCST.forecaster as _fc_pkg

for _, modname, _ in pkgutil.walk_packages(
    _fc_pkg.__path__,
    _fc_pkg.__name__ + ".",
):
    importlib.import_module(modname)

# ---------------------------------------------------------------------
# 3. Export every registered model as a top-level name
#    e.g., DLinearForecaster → from pytskit.forecasting import DLinearForecaster
# ---------------------------------------------------------------------

for name, cls in REGISTRY.items():
    globals()[cls.__name__] = cls
    __all__.append(cls.__name__)

