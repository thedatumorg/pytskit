"""TabPFN forecaster: external code, not shipped for licensing reasons (see ``pytskit/_not_included.py``)."""
from pytskit._not_included import require_model

from ..base import register


@register("tabpfn")
class TabPFNForecaster:
    """TabPFN forecaster. Needs external code that pytskit does not ship (licence)."""

    def __init__(self, *args, **kwargs):
        require_model("TabPFN")
