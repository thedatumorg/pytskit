"""TSC-RTF feature extraction: external code, not shipped for licensing reasons (see ``pytskit/_not_included.py``)."""
from pytskit._not_included import require_model

__all__ = ["TSCRTF"]


class TSCRTF:
    """TSC-RTF feature extraction. Needs external code that pytskit does not ship (licence)."""

    def __init__(self, *args, **kwargs):
        require_model("TSC-RTF")
