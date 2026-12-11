"""Every module can be imported and the public names exist."""

import importlib
import pkgutil

import pytest

import pytskit

TASKS = ["classification", "clustering", "anomaly_detection", "forecasting", "distance", "transform", "utils"]


def test_all_modules_can_be_imported():
    failed = {}
    for module in pkgutil.walk_packages(pytskit.__path__, "pytskit.", onerror=lambda name: None):
        try:
            importlib.import_module(module.name)
        except Exception as error:
            failed[module.name] = repr(error)
    assert not failed


@pytest.mark.parametrize("task", TASKS)
def test_public_names_exist(task):
    module = importlib.import_module(f"pytskit.{task}")
    missing = [name for name in getattr(module, "__all__", []) if not hasattr(module, name)]
    assert not missing
