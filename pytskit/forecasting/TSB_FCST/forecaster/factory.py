import importlib
import pkgutil
from .base import get_model_cls

def _import_submodules(package: str):
    pkg = importlib.import_module(package)
    for _, modname, ispkg in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
        importlib.import_module(modname)

# # Import all DL and stats forecasters
# _import_submodules("TSB_FCST.forecaster.deeplearning")
# _import_submodules("TSB_FCST.forecaster.statistical")
# _import_submodules("TSB_FCST.forecaster.machinelearning")
# _import_submodules("TSB_FCST.forecaster.foundationmodel")

# --- REWRITE DYNAMIC IMPORTS USING __package__ ---
base_package = __package__

# Import all DL and stats forecasters
_import_submodules(f"{base_package}.deeplearning")
_import_submodules(f"{base_package}.statistical")
_import_submodules(f"{base_package}.machinelearning")
_import_submodules(f"{base_package}.foundationmodel")

def create_forecaster(name: str, **kwargs):
    cls = get_model_cls(name)
    return cls(**kwargs)

def get_model_family(name: str) -> str:
    """Return 'dl' or 'stats' depending on module path of the model class."""
    cls = get_model_cls(name)
    module = cls.__module__
    if "deeplearning" in module.lower():
        return "DL"
    elif "stat" in module.lower():
        return "Stats"
    elif "machinelearning" in module.lower():
        return "ML"
    elif "foundation" in module.lower():
        return "FM"
    else:
        return "unknown"