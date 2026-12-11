"""OmniScaleCNN classifier: external code, not shipped for licensing reasons (see ``pytskit/_not_included.py``)."""
from pytskit._not_included import require_model

__all__ = ["OmniScaleCNNClassifier"]


class OmniScaleCNNClassifier:
    """OmniScaleCNN classifier. Needs external code that pytskit does not ship (licence)."""

    def __init__(self, *args, **kwargs):
        require_model("OmniScaleCNN")
