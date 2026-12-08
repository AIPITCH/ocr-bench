"""SPICE: Semantic Propositional Image Caption Evaluation (Anderson et al., 2016).

Both texts are parsed into scene graphs (objects, attributes, relations), and
their semantic tuples are matched (same lemma or WordNet synonym):

* precision = matched candidate tuples / candidate tuples
  (are the objects, attributes and relations the model wrote in the ground truth?)
* recall    = matched candidate tuples / reference tuples
  (are those of the ground truth covered?)
* F1        = harmonic mean (primary value, the SPICE score)

The metric does not run in this process: it is the ``spice`` module of ocr_hub
(``ocr_hub/models/spice``, its own environment, a Python port of
https://github.com/peteanderson80/SPICE with spaCy and NLTK's WordNet instead
of Stanford CoreNLP and Meteor), reached on ``/upstream/spice/v1/compare``. It
has the ocr_hub ``comparison`` capability, so only this tool uses it
(``run.py`` does not offer it). The hub must be running
(``make start_ocr_hub``). The spaCy model is set on the hub side, in
``ocr_hub/llama-swap/models.d/spice.yaml``.

SPICE was designed for English captions: it ignores word order, punctuation and
most numbers, and on other languages only lemmas can match.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from . import register_metric
from .base import Metric

TIMEOUT = 1800   # seconds; the first request starts the hub module (and may download WordNet)


@register_metric
class SPICE(Metric):
    name = "spice"
    label = "SPICE"
    description = "SPICE scene-graph tuple matching (objects, attributes, relations)"
    primary = "f1"
    values = ("f1", "precision", "recall")
    value_range = (0.0, 1.0)
    default_config = {
        "hub_url": "http://127.0.0.1:8080",   # ocr_hub (llama-swap, or ollama_api.py on :11435)
        "model": "spice",                     # hub model id
        "synsets": True,               # WordNet synonym matching (false = exact lemmas, SPICE -noSynsets)
        "subset": "all",               # all, object, attribute, relation, color, count, size (SPICE -subset)
    }

    def info(self):
        d = super().info()
        if getattr(self, "_runtime", None):
            d["runtime"] = self._runtime
        return d

    def compute(self, pairs):
        cfg = self.config
        options = {k: v for k, v in cfg.items() if k not in ("hub_url", "model")}
        body = {"model": cfg["model"], "ocr_options": options,
                "candidates": [p.candidate_text for p in pairs], "references": [p.reference_text for p in pairs]}
        headers = {"Content-Type": "application/json"}
        # /v1/compare is not an OpenAI route: llama-swap reaches it through /upstream/<model>/
        url = "{}/upstream/{}/v1/compare".format(cfg["hub_url"].rstrip("/"), cfg["model"])
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                res = json.load(r)
        except urllib.error.HTTPError as e:
            raise RuntimeError("{}: {} answered HTTP {}: {}".format(
                self.name, url, e.code, e.read().decode("utf-8", "replace")[:500])) from e
        except (urllib.error.URLError, OSError) as e:
            raise RuntimeError("{}: cannot reach ocr_hub at {} ({}). Start it (make start_ocr_hub) or set "
                               "{}.hub_url".format(self.name, url, getattr(e, "reason", e), self.name)) from e
        self._runtime = res.get("comparison_info") or {}
        return [{k: d[k] for k in self.values} for d in sorted(res["data"], key=lambda d: d["index"])]
