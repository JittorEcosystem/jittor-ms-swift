"""Tiny process-local import shims for dependencies unused by the optimizer."""
import importlib
import sys
from types import ModuleType


class _UnusedLogger:
    """Moonlight's toy_train logger is only used by its unexecuted __main__."""

    def add(self, *args, **kwargs):
        return 0

    def info(self, *args, **kwargs):
        return None


def install_moonlight_logger_if_missing():
    """Use a no-op logger only when importing the approved optimizer source.

    The approved Moonlight file imports ``loguru`` at module import time, but
    its Muon class never references the logger. The only ``add``/``info`` calls
    are in the example script's ``__main__`` training path, which this harness
    does not execute. This is an in-memory test-process adapter, not a package
    install or a change to Moonlight.
    """
    if sys.modules.get("loguru") is not None:
        return False
    try:
        importlib.import_module("loguru")
        return False
    except ModuleNotFoundError as exc:
        if exc.name != "loguru":
            raise
    sys.modules.pop("loguru", None)
    module = ModuleType("loguru")
    module.logger = _UnusedLogger()
    sys.modules["loguru"] = module
    print("CUDA-30 test-only import shim active: Moonlight loguru (unused by Muon.step)")
    return True
