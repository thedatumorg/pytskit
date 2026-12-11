"""
Unified data namespace for forecasting.

Re-exports everything inside:
    pytskit.forecasting.TSB_FCST.data

Users can import with:
    from pytskit.forecasting.data import load_dataset, load_csv, ...

instead of the much longer:
    from pytskit.forecasting.TSB_FCST.data.loaders import load_dataset
"""

import pkgutil
import importlib

# root of the original data package
import pytskit.forecasting.TSB_FCST.data as _data_pkg

__all__ = []

# walk through all submodules under TSB_FCST/data/
for _, module_name, _ in pkgutil.walk_packages(
    _data_pkg.__path__,
    _data_pkg.__name__ + ".",
):
    module = importlib.import_module(module_name)

    # export every public attribute from the module
    for attr in dir(module):
        if not attr.startswith("_"):  # ignore private names
            globals()[attr] = getattr(module, attr)
            __all__.append(attr)
