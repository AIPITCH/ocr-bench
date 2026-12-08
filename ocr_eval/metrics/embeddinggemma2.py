"""EmbeddingGemma 2 cosine similarity: overall semantic similarity.

Both texts are embedded with google/embeddinggemma-2 (mask-aware mean pooling,
L2-normalised, 768 dims, 8K-token context) using the symmetric
"sentence similarity" task prompt (``prompt_name="STS"`` =
``task: sentence similarity | query: ``), and the cosine of the two
embeddings is reported.

The model does not run in this process: it is the ``embeddinggemma2`` module of
ocr_hub (``ocr_hub/models/embeddinggemma2``, its own environment), reached on
``/v1/embeddings``. The hub must be running (``make start_ocr_hub``). Model
settings (model id, device, dtype, max_seq_length) are set on the hub side, in
``ocr_hub/llama-swap/models.d/embeddinggemma2.yaml``.

Note: embedding cosines are anisotropic: unrelated texts usually still score
well above 0 (often 0.6-0.8 with this model), so compare models against each
other rather than reading the value as a percentage.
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
class EmbeddingGemma2Similarity(Metric):
    name = "embeddinggemma2"
    label = "EmbeddingGemma2"
    description = "EmbeddingGemma 2 cosine similarity (overall semantic similarity)"
    primary = "cosine"
    values = ("cosine",)
    value_range = (-1.0, 1.0)
    default_config = {
        "hub_url": "http://127.0.0.1:8080",   # ocr_hub (llama-swap, or ollama_api.py on :11435)
        "model": "embeddinggemma2",           # hub model id
        "prompt_name": "STS",        # symmetric similarity prompt; None = no task prefix
        "batch_size": 8,
        "truncate_dim": None,       # Matryoshka: 512, 256 or 128 for faster / smaller
    }

    def empty_values(self, pair):
        c, r = pair.candidate_text.strip(), pair.reference_text.strip()
        if c and r:
            return None
        return {"cosine": 1.0 if (not c and not r) else 0.0}   # "no answer" = no similarity

    def info(self):
        d = super().info()
        if getattr(self, "_runtime", None):
            d["runtime"] = self._runtime
        return d

    def _embed(self, texts):
        cfg = self.config
        body = {"model": cfg["model"], "input": texts,
                "ocr_options": {"prompt_name": cfg["prompt_name"], "batch_size": int(cfg["batch_size"])}}
        if cfg["truncate_dim"]:
            body["dimensions"] = int(cfg["truncate_dim"])
        headers = {"Content-Type": "application/json"}
        url = cfg["hub_url"].rstrip("/") + "/v1/embeddings"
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
        info = dict(res.get("embedding_info") or {})
        self._truncated += info.pop("truncated", 0)
        self._runtime = info
        return [d["embedding"] for d in sorted(res["data"], key=lambda d: d["index"])]

    def compute(self, pairs):
        import numpy as np

        texts = sorted({t for p in pairs for t in (p.candidate_text, p.reference_text)}, key=len, reverse=True)
        self._truncated, n = 0, int(self.config["batch_size"])
        emb = [v for i in range(0, len(texts), n) for v in self._embed(texts[i:i + n])]
        if self._truncated:
            self.warnings.append("{}: {} text(s) longer than {} tokens were truncated".format(
                self.name, self._truncated, self._runtime.get("max_seq_length")))
        emb = np.asarray(emb, dtype=np.float32)
        emb /= np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
        index = {t: i for i, t in enumerate(texts)}
        return [{"cosine": float(np.dot(emb[index[p.candidate_text]], emb[index[p.reference_text]]))}
                for p in pairs]
