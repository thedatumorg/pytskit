"""
Unified utils namespace for forecasting.

Re-exports everything inside:
    pytskit.forecasting.TSB_FCST.utils
so users can import utilities via:
    from pytskit.forecasting.utils import function_name
"""

import pkgutil
import importlib

# root of the original utilities package
import pytskit.forecasting.TSB_FCST.utils as _utils_pkg

__all__ = []

# walk through all submodules under TSB_FCST/utils/
for _, module_name, _ in pkgutil.walk_packages(
    _utils_pkg.__path__,
    _utils_pkg.__name__ + ".",
):
    module = importlib.import_module(module_name)

    # export every public attribute from the module
    for attr in dir(module):
        if not attr.startswith("_"):  # ignore private names
            globals()[attr] = getattr(module, attr)
            __all__.append(attr)