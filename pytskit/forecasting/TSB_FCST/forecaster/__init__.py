from .base import register, get_model_cls

import os
import pkgutil

# import base registry so that @register works
from .base import register, get_model_cls

# auto-import all modules in this package except base.py and __init__.py
package_dir = os.path.dirname(__file__)
for _, module_name, _ in pkgutil.iter_modules([package_dir]):
    if module_name not in ("base", "__init__"):
        __import__(f"{__name__}.{module_name}")