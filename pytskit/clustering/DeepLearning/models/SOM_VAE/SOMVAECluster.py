"""SOM-VAE clustering: external code, not shipped for licensing reasons (see ``pytskit/_not_included.py``)."""
from pytskit._not_included import require_model

__all__ = ["SOMVAECluster"]


class SOMVAECluster:
    """SOM-VAE clustering. Needs external code that pytskit does not ship (licence)."""

    def __init__(self, *args, **kwargs):
        require_model("SOM-VAE")
