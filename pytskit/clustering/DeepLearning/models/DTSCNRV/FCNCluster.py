"""FCN clustering: external code, not shipped for licensing reasons (see ``pytskit/_not_included.py``)."""
from pytskit._not_included import require_model

__all__ = ["FCNCluster"]


class FCNCluster:
    """FCN clustering. Needs external code that pytskit does not ship (licence)."""

    def __init__(self, *args, **kwargs):
        require_model("FCN (clustering)")
