"""One-Fits-All (GPT4TS) anomaly detector: external code, not shipped for licensing reasons (see ``pytskit/_not_included.py``)."""
from pytskit._not_included import require_model

__all__ = ["OFA"]


class OFA:
    """One-Fits-All (GPT4TS) anomaly detector. Needs external code that pytskit does not ship (licence)."""

    def __init__(self, *args, **kwargs):
        require_model("One-Fits-All (GPT4TS)")
