"""BERTScore: token-level semantic alignment (Zhang et al., 2020).

Every token of the candidate is greedily matched to its most similar token of
the reference (cosine of contextual embeddings) and vice-versa:

* precision = mean over candidate tokens of their best match in the reference
  (is what the model wrote present in the ground truth?)
* recall    = mean over reference tokens of their best match in the candidate
  (is the ground truth fully covered?)
* F1        = harmonic mean (primary value)

Raw scores are compressed near the top: two unrelated sentences already get
about 0.83-0.85 with xlm-roberta-large (bert_score's baselines), a garbage
answer ("***") against a page about 0.73. Scores are therefore rescaled with
bert_score's baseline by default (``rescale_with_baseline``, ``lang: en``;
the baselines of the other available languages are within 0.03):
``(score - baseline) / (1 - baseline)``, so that unrelated texts score about 0
(can go below) and identical texts 1.

The model does not run in this process: it is the ``bertscore`` module of
ocr_hub (``ocr_hub/models/bertscore``, its own environment), reached on
``/upstream/bertscore:561m/v1/compare``. It has the ocr_hub ``comparison`` capability,
so only this tool uses it (``run.py`` does not offer it). The hub must be
running (``make start_ocr_hub``). Model settings (model_type, num_layers,
max_length, device, dtype) are set on the hub side, in
``ocr_hub/llama-swap/models.d/bertscore.yaml``.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from . import register_metric
from .base import Metric

TIMEOUT = 1800   # seconds; the first request starts the hub module (and may download the weights)


@register_metric
class BERTScore(Metric):
    name = "bertscore"
    label = "BERTScore"
    description = "BERTScore greedy token matching (token-level semantic alignment)"
    primary = "f1"
    values = ("f1", "precision", "recall")
    value_range = (0.0, 1.0)
    default_config = {
        "hub_url": "http://127.0.0.1:8080",   # ocr_hub (llama-swap, or ollama_api.py on :11435)
        "model": "bertscore:561m",                 # hub model id
        "idf": False,                  # idf weights computed on the ground-truth references
        "rescale_with_baseline": True, # raw scores of unrelated texts are ~0.85 (xlm-roberta-large): rescale to ~0
        "lang": "en",                  # baseline of rescale_with_baseline (e.g. "en", "fr", "de"; no "ru")
        "baseline_path": None,         # path on the ocr_hub machine
        "long_text": "window",         # "window" (sliding windows) or "truncate" (= bert_score)
        "window_overlap": 128,         # tokens shared by two consecutive windows
        "batch_size": 16,
        "candidate_chunk": 64,         # distinct candidates embedded at once (memory bound)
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
        info = dict(res.get("comparison_info") or {})
        truncated = info.pop("truncated", 0)
        if truncated:
            self.warnings.append("{}: {} text(s) longer than {} tokens were truncated".format(
                self.name, truncated, info.get("max_length")))
        self._runtime = info
        return [{k: d[k] for k in self.values} for d in sorted(res["data"], key=lambda d: d["index"])]
