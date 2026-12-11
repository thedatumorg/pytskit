"""Models that need external code can be imported and explain why they cannot be used."""

import importlib

import pytest

from pytskit._not_included import NOT_INCLUDED, ModelNotIncludedError, require_model


@pytest.mark.parametrize("name", NOT_INCLUDED)
def test_message(name):
    with pytest.raises(ModelNotIncludedError, match="external code"):
        require_model(name)


@pytest.mark.parametrize(
    "task, name",
    [
        ("classification", "Quant"),
        ("classification", "HydraClassifier"),
        ("clustering", "OFACluster"),
        ("anomaly_detection", "OFA"),
        ("transform", "TSCRTF"),
    ],
)
def test_models_raise(task, name):
    model = getattr(importlib.import_module(f"pytskit.{task}"), name)
    with pytest.raises(ModelNotIncludedError):
        model()
