"""Metric plugin API.

A metric receives a batch of ``Pair`` objects (one model answer vs one
ground-truth reference, both already parsed by their output format and
normalised) and returns, for every pair, a dict of named float values. One of
them is the metric's ``primary`` value, used for rankings and to pick the best
reference when an entry has several.

Minimal plugin::

    from ocr_eval.metrics import Metric, register_metric

    @register_metric
    class ExactMatch(Metric):
        name = "exact_match"
        label = "Exact match"
        description = "1 if normalised texts are identical"
        primary = "match"
        values = ("match",)

        def compute(self, pairs):
            return [{"match": float(p.candidate_text == p.reference_text)} for p in pairs]

Load it with ``./compare.py evaluate --plugin path/to/file.py -M exact_match ...``
or expose it through the ``ocr_eval.metrics`` entry-point group of an installed
package.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

from ..formats import Parsed


@dataclass
class Pair:
    candidate: Parsed                 # model answer (parsed)
    reference: Parsed                 # ground-truth reference (parsed)
    candidate_text: str               # normalised text views
    reference_text: str
    meta: dict[str, Any] = field(default_factory=dict)   # model, file, prompt, format, language...


class Metric(ABC):
    #: registry key, used on the command line and in metrics config files
    name: ClassVar[str] = ""
    #: human-readable column title
    label: ClassVar[str] = ""
    description: ClassVar[str] = ""
    #: name of the value used for ranking / best-reference selection
    primary: ClassVar[str] = "score"
    #: all values returned for each pair (primary included), in display order
    values: ClassVar[tuple[str, ...]] = ("score",)
    higher_is_better: ClassVar[bool] = True
    #: value range, informative (shown in reports)
    value_range: ClassVar[tuple[float, float] | None] = (0.0, 1.0)
    #: output formats the metric applies to (None = all)
    formats: ClassVar[tuple[str, ...] | None] = None
    #: True if compute() only looks at candidate_text / reference_text. The engine
    #: then scores every distinct (candidate_text, reference_text) pair only once.
    text_only: ClassVar[bool] = True
    #: default configuration; user config is merged on top and stored in self.config
    default_config: ClassVar[dict[str, Any]] = {}

    def __init__(self, **config):
        unknown = set(config) - set(self.default_config)
        if unknown:
            raise ValueError("{}: unknown option(s) {} (known: {})".format(
                self.name, ", ".join(sorted(unknown)), ", ".join(sorted(self.default_config)) or "none"))
        self.config = {**self.default_config, **config}
        self.warnings: list[str] = []
        self._ready = False

    # -- lifecycle ----------------------------------------------------------
    def setup(self) -> None:
        """Load models / resources. Called once, lazily, before the first compute()."""

    def teardown(self) -> None:
        """Free resources (GPU memory...). Called once all pairs are scored."""

    def info(self) -> dict[str, Any]:
        """Description stored in the comparison report (add model versions etc.)."""
        return {"name": self.name, "label": self.label or self.name, "description": self.description,
                "primary": self.primary, "values": list(self.values), "higher_is_better": self.higher_is_better,
                "range": list(self.value_range) if self.value_range else None, "config": self.config}

    def applies_to(self, fmt: str) -> bool:
        return self.formats is None or fmt in self.formats

    # -- scoring --------------------------------------------------------------
    def empty_values(self, pair: Pair) -> dict[str, float] | None:
        """Scores for degenerate pairs, without running the model.

        Default: both texts empty -> perfect score, one empty -> worst score.
        Return None to let compute() handle the pair.
        """
        c, r = pair.candidate_text.strip(), pair.reference_text.strip()
        if c and r:
            return None
        lo, hi = self.value_range or (0.0, 1.0)
        good, bad = (hi, lo) if self.higher_is_better else (lo, hi)
        v = good if (not c and not r) else bad
        return {k: v for k in self.values}

    @abstractmethod
    def compute(self, pairs: list[Pair]) -> list[dict[str, float]]:
        """Return one {value_name: float} dict per pair, in order."""

    def score(self, pairs: list[Pair]) -> list[dict[str, float]]:
        """Engine entry point: handles degenerate pairs, lazy setup, sanity checks."""
        out: list[dict[str, float] | None] = [self.empty_values(p) for p in pairs]
        todo = [i for i, v in enumerate(out) if v is None]
        if todo:
            if not self._ready:
                self.setup()
                self._ready = True
            computed = self.compute([pairs[i] for i in todo])
            if len(computed) != len(todo):
                raise RuntimeError("{}.compute returned {} results for {} pairs".format(self.name, len(computed), len(todo)))
            for i, v in zip(todo, computed):
                if self.primary not in v:
                    raise RuntimeError("{}.compute result misses primary value '{}'".format(self.name, self.primary))
                out[i] = {k: float(x) for k, x in v.items()}
        return out  # type: ignore[return-value]
