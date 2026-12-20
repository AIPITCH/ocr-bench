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

Embedding cosines are anisotropic: unrelated texts still score well above 0
(0.73-0.78 on average with this model, depending on the prompt; "***"
against a page description scores 0.68). Like BERTScore's ``rescale_with_baseline``, the cosine
is therefore rescaled by default: ``(cosine - baseline) / (1 - baseline)``, so
that unrelated texts score about 0 (can go below), identical texts 1. The
default baseline (BASELINE) is the mean cosine between the ground-truth
references of different images of the same prompt (ocr-bench ground truth,
6 prompts, about 100 images each, google/embeddinggemma-2, STS prompt, 768
dims); re-measure it when changing model, prompt_name or truncate_dim.

``embeddinggemma2_facts`` (scene-level precision / recall in embedding space):
a single cosine hides missing information, so both texts are split into facts
(lines of fact-line / JSON-fact answers; lines, sentences and clauses of free
text), every fact is embedded, and predicted facts are matched one-to-one,
greedily by similarity, to ground-truth facts (match = rescaled cosine >=
threshold):

* precision = matched facts / predicted facts (is what the model said true?)
* recall    = matched facts / ground-truth facts (is the scene fully covered?)
* F1        = harmonic mean (primary value)

GT "Two pedestrians crossing a street while a white bus waits." = facts
{two pedestrians, crossing street, white bus waiting}, prediction "People
crossing the road." = {people crossing road}: precision 1.0, recall 0.33,
F1 0.5.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

from . import register_metric
from .base import Metric

TIMEOUT = 1800   # seconds; the first request starts the hub module (and may download the weights)
BASELINE = 0.76  # mean cosine of unrelated texts (google/embeddinggemma-2, STS prompt, 768 dims)
# facts of free text: lines, sentences, clauses (; and "while" / "whereas")
FACT_SPLIT = (r"\n+|(?:(?<=\w{3}[.!?])|" r'(?<=[)"»*][.!?]))\s+(?=\W*[A-Z\u0400-\u042f\d])'   # not after Dr. / г.
              r"|\s*;\s*|,?\s+(?:while|whereas)\s+")
FACT_FORMATS = ("fact_lines", "fact_json")   # answers already made of one fact per line
FACT_PROMPTS = ("image-facts-structured", "image-facts-unstructured")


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
        "model": "embeddinggemma2:740m",           # hub model id
        "prompt_name": "STS",        # symmetric similarity prompt; None = no task prefix
        "batch_size": 8,
        "truncate_dim": None,       # Matryoshka: 512, 256 or 128 for faster / smaller
        "rescale_with_baseline": True,   # (cosine - baseline) / (1 - baseline): unrelated texts ~0
        "baseline": BASELINE,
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

    def _rescale(self, cos):
        if not self.config["rescale_with_baseline"]:
            return cos
        b = float(self.config["baseline"])
        return (cos - b) / (1 - b)

    def _embed_texts(self, texts):
        """Distinct texts -> (normalised embeddings [n, d], {text: row})."""
        import numpy as np

        texts = sorted(set(texts), key=len, reverse=True)
        self._truncated, n = 0, int(self.config["batch_size"])
        emb = [v for i in range(0, len(texts), n) for v in self._embed(texts[i:i + n])]
        if self._truncated:
            self.warnings.append("{}: {} text(s) longer than {} tokens were truncated".format(
                self.name, self._truncated, self._runtime.get("max_seq_length")))
        emb = np.asarray(emb, dtype=np.float32)
        emb /= np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
        return emb, {t: i for i, t in enumerate(texts)}

    def compute(self, pairs):
        import numpy as np

        emb, index = self._embed_texts(t for p in pairs for t in (p.candidate_text, p.reference_text))
        return [{"cosine": self._rescale(float(np.dot(emb[index[p.candidate_text]], emb[index[p.reference_text]])))}
                for p in pairs]


def split_facts(text, pattern):
    facts = []
    for f in re.split(pattern, text):
        f = re.sub(r"^\s*(?:[-*+>#|]+|\d+[.)])\s*", "", f).strip(" \t*_.,:|")   # bullets, headings, numbering
        if re.search(r"\w", f):
            facts.append(f)
    return facts


@register_metric
class EmbeddingGemma2Facts(EmbeddingGemma2Similarity):
    name = "embeddinggemma2_facts"
    label = "EmbeddingGemma2 facts"
    description = "EmbeddingGemma 2 fact matching (scene-level semantic precision / recall)"
    primary = "f1"
    values = ("f1", "precision", "recall")
    value_range = (0.0, 1.0)
    default_config = {
        **EmbeddingGemma2Similarity.default_config,
        "threshold": 0.5,           # rescaled cosine (raw cosine if rescale_with_baseline is false) to match
        "split": FACT_SPLIT,        # regex splitting free text into facts
    }
    empty_values = Metric.empty_values

    def _facts(self, pair, text):
        if pair.meta.get("prompt") in FACT_PROMPTS or pair.meta.get("format") in FACT_FORMATS:
            return split_facts(text, r"\n+")
        return split_facts(text, self.config["split"])

    def compute(self, pairs):
        facts = [(self._facts(p, p.candidate_text), self._facts(p, p.reference_text)) for p in pairs]
        return [fact_scores(n, m, matches) for n, m, matches in self.match(facts)]

    def match(self, facts):
        """Keep the actual pairs so other metrics can reuse the same alignment."""
        import numpy as np

        if any(c and r for c, r in facts):
            emb, index = self._embed_texts(f for c, r in facts if c and r for f in c + r)
        out = []
        for c, r in facts:
            matches = []
            out.append((len(c), len(r), matches))
            if not c or not r:
                continue
            sim = self._rescale(emb[[index[f] for f in c]] @ emb[[index[f] for f in r]].T)
            while sim.max() >= float(self.config["threshold"]):   # greedy one-to-one matching
                i, j = np.unravel_index(sim.argmax(), sim.shape)
                matches.append((c[i], r[j]))
                sim[i, :], sim[:, j] = -np.inf, -np.inf
        return out


def fact_scores(predicted, expected, matches, scores=None):
    """Unmatched facts contribute zero, but still count in the denominators."""
    if not predicted or not expected:
        return dict.fromkeys(("f1", "precision", "recall"), float(not predicted and not expected))
    if scores is None:
        precision, recall = len(matches) / predicted, len(matches) / expected
    else:
        precision = sum(max(0, scores[p]["precision"]) for p in matches) / predicted
        recall = sum(max(0, scores[p]["recall"]) for p in matches) / expected
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"f1": f1, "precision": precision, "recall": recall}
