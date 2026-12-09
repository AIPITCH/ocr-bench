"""Metric registry.

Built-in metrics are registered on import. Third-party metrics can be added:

* with ``--plugin some/file.py`` or ``--plugin some.module`` on the command line,
* or by an installed package declaring an entry point in group ``ocr_eval.metrics``
  (the entry point just has to import the module defining the metric).
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import sys
from pathlib import Path

from .base import Metric, Pair

METRICS: dict[str, type[Metric]] = {}

#: metrics run when none is selected explicitly
DEFAULT_METRICS = ("embeddinggemma2", "embeddinggemma2_facts", "bertscore", "spice")


def register_metric(cls: type[Metric]) -> type[Metric]:
    if not cls.name:
        raise ValueError("{} has no name".format(cls.__name__))
    if cls.primary not in cls.values:
        raise ValueError("{}: primary value '{}' not in values {}".format(cls.name, cls.primary, cls.values))
    existing = METRICS.get(cls.name)
    if existing is not None and existing is not cls and existing.__qualname__ != cls.__qualname__:
        raise ValueError("metric name '{}' already registered by {}".format(cls.name, existing))
    METRICS[cls.name] = cls
    return cls


def get_metric(name: str, config: dict | None = None) -> Metric:
    try:
        cls = METRICS[name]
    except KeyError:
        raise ValueError("Unknown metric '{}' (available: {})".format(name, ", ".join(sorted(METRICS)))) from None
    return cls(**(config or {}))


def load_plugin(spec: str) -> None:
    """Import a metric plugin given as a .py path or a dotted module name."""
    p = Path(spec)
    if p.suffix == ".py" and p.is_file():
        mod_name = "ocr_eval_plugin_" + p.stem
        s = importlib.util.spec_from_file_location(mod_name, p)
        module = importlib.util.module_from_spec(s)
        sys.modules[mod_name] = module
        s.loader.exec_module(module)  # type: ignore[union-attr]
    else:
        importlib.import_module(spec)


def load_entry_points() -> list[str]:
    errors = []
    try:
        eps = importlib.metadata.entry_points(group="ocr_eval.metrics")
    except Exception:  # noqa: BLE001
        return errors
    for ep in eps:
        try:
            ep.load()
        except Exception as e:  # noqa: BLE001
            errors.append("metric entry point {} failed: {}".format(ep.name, e))
    return errors


# built-in metrics (heavy imports happen in setup(), not here)
from . import embeddinggemma2, bertscore, spice  # noqa: E402,F401

__all__ = ["Metric", "Pair", "METRICS", "DEFAULT_METRICS", "register_metric", "get_metric",
           "load_plugin", "load_entry_points"]
