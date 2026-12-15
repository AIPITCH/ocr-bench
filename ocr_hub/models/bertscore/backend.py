"""BERTScore: token-level semantic alignment (Zhang et al., 2020), served on /v1/compare.

Used by ocr-bench's `compare.py` (metric `bertscore`) only: its llama-swap entry
declares the ocr_hub `comparison` capability, so `run.py` does not offer it.

Every token of the candidate is greedily matched to its most similar token of
the reference (cosine of contextual embeddings) and vice-versa:

* precision = mean over candidate tokens of their best match in the reference
  (is what the model wrote present in the ground truth?)
* recall    = mean over reference tokens of their best match in the candidate
  (is the ground truth fully covered?)
* F1        = harmonic mean (primary value)

This is a re-implementation of ``bert_score.score`` (same tokenisation, layer
choice, special-token handling, idf weighting and baseline rescaling; it gives
the same numbers on texts that fit in the encoder) with one addition required
by OCR pages: texts longer than the encoder window (512 tokens for most BERT
models) are embedded with overlapping sliding windows instead of being silently
truncated (``long_text: window``; ``truncate`` reproduces bert_score exactly).

The default encoder is multilingual (xlm-roberta-large, layer 17, as in
bert_score's own table) because the benchmark images are not English-only. For
English-only data, ``model_type: microsoft/deberta-xlarge-mnli`` (layer 40) or
``roberta-large`` (layer 17) are bert_score's recommended choices.

CLI options:  model_type=xlm-roberta-large  num_layers=...  max_length=...  device=cpu|cuda|mps
              dtype=float32|bfloat16|float16
Per request:  idf=false  rescale_with_baseline=false  lang=...  baseline_path=...
              long_text=window|truncate  window_overlap=128  batch_size=16  candidate_chunk=64
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from ocrserve import Backend

# subset of bert_score.utils.model2layers, used when bert_score is not installed
_MODEL2LAYERS = {
    "bert-base-uncased": 9, "bert-large-uncased": 18, "bert-base-cased": 9, "bert-large-cased": 18,
    "bert-base-multilingual-cased": 9, "roberta-base": 10, "roberta-large": 17,
    "xlm-roberta-base": 9, "xlm-roberta-large": 17, "FacebookAI/xlm-roberta-large": 17,
    "FacebookAI/roberta-large": 17, "microsoft/deberta-xlarge-mnli": 40, "microsoft/deberta-large-mnli": 18,
    "distilbert-base-multilingual-cased": 5, "allenai/scibert_scivocab_uncased": 8,
}


def default_num_layers(model_type: str) -> int | None:
    try:
        from bert_score.utils import model2layers
        if model_type in model2layers:
            return model2layers[model_type]
    except Exception:  # noqa: BLE001
        pass
    return _MODEL2LAYERS.get(model_type) or _MODEL2LAYERS.get(model_type.split("/")[-1])


def resolve_device(device: str | None) -> str:
    import torch

    if device and device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(dtype: str | None, device: str):
    import torch

    if dtype in (None, "auto"):
        if device.startswith("cuda") and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float32          # bf16 on CPU is slow and less precise
    return {"float32": torch.float32, "fp32": torch.float32, "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16, "float16": torch.float16, "fp16": torch.float16}[dtype]


class BERTScoreBackend(Backend):
    name = "bertscore"
    load_config = {                    # CLI --opt (load time)
        "model_type": "xlm-roberta-large",
        "num_layers": None,            # None = bert_score's recommended layer for model_type
        "max_length": None,            # None = tokenizer.model_max_length
        "device": "auto",
        "dtype": "auto",
    }
    request_config = {                 # per-request ocr_options (> CLI --opt > default)
        "idf": False,                  # idf weights computed on the references of the request
        "rescale_with_baseline": False,
        "lang": None,                  # needed by rescale_with_baseline (e.g. "en", "fr", "de")
        "baseline_path": None,
        "long_text": "window",         # "window" (sliding windows) or "truncate" (= bert_score)
        "window_overlap": 128,         # tokens shared by two consecutive windows
        "batch_size": 16,
        "candidate_chunk": 64,         # distinct candidates embedded at once (memory bound)
    }

    # -- setup ------------------------------------------------------------------
    def load(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        cfg = self.config = {k: self.options.get(k, v) for k, v in self.load_config.items()}
        self.num_layers = cfg["num_layers"] if cfg["num_layers"] is not None else default_num_layers(cfg["model_type"])
        if self.num_layers is None:
            raise ValueError("bertscore: no default layer known for {}, set num_layers".format(cfg["model_type"]))
        self.device = resolve_device(cfg["device"])
        dtype = resolve_dtype(cfg["dtype"], self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(cfg["model_type"])
        from transformers.utils import logging as hf_logging
        previous = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()  # hide the "lm_head UNEXPECTED" load report
        try:
            model = AutoModel.from_pretrained(cfg["model_type"], dtype=dtype)
        finally:
            hf_logging.set_verbosity(previous)
        if hasattr(model, "decoder") and hasattr(model, "encoder"):
            model = model.encoder
        self.model = model.eval().to(self.device)
        n_layers = getattr(self.model.config, "num_hidden_layers", None)
        if n_layers is not None and not 0 <= self.num_layers <= n_layers:
            raise ValueError("bertscore: num_layers must be in [0, {}]".format(n_layers))

        max_len = cfg["max_length"] or self.tokenizer.model_max_length
        mpe = getattr(self.model.config, "max_position_embeddings", None)
        if not max_len or max_len > 100_000:
            max_len = (mpe - 2) if mpe else 512
        self.max_len = int(max_len)
        self._prefix_space = any(k in type(self.tokenizer).__name__ for k in ("Roberta", "GPT2", "Bart", "Longformer"))
        self.prefix, self.suffix = self._special_affixes()
        self.window = self.max_len - len(self.prefix) - len(self.suffix)
        self._torch = torch
        self._truncated = 0

    def _special_affixes(self) -> tuple[list[int], list[int]]:
        """Special tokens the tokenizer adds around a single sequence ([CLS] ... [SEP], <s> ... </s>)."""
        probe = "a b c"
        bare = self._ids(probe)
        full = self.tokenizer(probe, add_special_tokens=True)["input_ids"]
        for i in range(len(full) - len(bare) + 1):
            if full[i:i + len(bare)] == bare:
                return full[:i], full[i + len(bare):]
        raise RuntimeError("bertscore: cannot locate special tokens of {}".format(self.config["model_type"]))

    def _load_baseline(self):
        import csv
        import os

        path = self.config["baseline_path"]
        if not path:
            if not self.config["lang"]:
                raise ValueError("bertscore: rescale_with_baseline needs lang (or baseline_path)")
            import bert_score
            path = os.path.join(os.path.dirname(bert_score.__file__), "rescale_baseline",
                                self.config["lang"], self.config["model_type"] + ".tsv")
        with open(path) as f:
            rows = list(csv.DictReader(f))
        row = rows[self.num_layers]
        return {"precision": float(row["P"]), "recall": float(row["R"]), "f1": float(row["F"])}

    # -- embedding ----------------------------------------------------------------
    def _ids(self, text: str) -> list[int]:
        text = text.strip()
        kw = {"add_special_tokens": False, "verbose": False}
        if self._prefix_space:
            kw["add_prefix_space"] = True
        try:
            return self.tokenizer(text, **kw)["input_ids"]
        except TypeError:
            kw.pop("add_prefix_space", None)
            return self.tokenizer(text, **kw)["input_ids"]

    def _windows(self, ids: list[int]) -> list[tuple[int, list[int]]]:
        if len(ids) <= self.window:
            return [(0, ids)]
        if self.config["long_text"] == "truncate":
            self._truncated += 1
            return [(0, ids[:self.window])]
        step = self.window - self.overlap
        starts = list(range(0, len(ids) - self.window + 1, step))
        if starts[-1] + self.window < len(ids):
            starts.append(len(ids) - self.window)
        return [(s, ids[s:s + self.window]) for s in starts]

    def _embed(self, texts: list[str]) -> dict[str, tuple]:
        """text -> (normalised embeddings [n, d] incl. special tokens, token ids or -1 for specials)."""
        torch = self._torch
        jobs = []          # (text_index, window_start, window_ids)
        tok_ids = []
        for ti, t in enumerate(texts):
            ids = self._ids(t)
            tok_ids.append(ids)
            for start, w in self._windows(ids):
                jobs.append((ti, start, w))
        order = sorted(range(len(jobs)), key=lambda j: len(jobs[j][2]), reverse=True)
        outputs = [None] * len(jobs)
        bs = int(self.config["batch_size"])
        pad = self.tokenizer.pad_token_id or 0
        with torch.no_grad():
            for b in range(0, len(order), bs):
                batch = order[b:b + bs]
                inputs = [self.prefix + jobs[j][2] + self.suffix for j in batch]
                L = max(map(len, inputs))
                input_ids = torch.full((len(batch), L), pad, dtype=torch.long)
                mask = torch.zeros((len(batch), L), dtype=torch.long)
                for k, seq in enumerate(inputs):
                    input_ids[k, :len(seq)] = torch.tensor(seq)
                    mask[k, :len(seq)] = 1
                out = self.model(input_ids=input_ids.to(self.device), attention_mask=mask.to(self.device),
                                 output_hidden_states=True)
                hidden = out.hidden_states[self.num_layers].float()
                for k, j in enumerate(batch):
                    seq = inputs[k]
                    special = [1] * len(self.prefix) + [0] * len(jobs[j][2]) + [1] * len(self.suffix)
                    outputs[j] = (hidden[k, :len(seq)], special)

        result = {}
        for ti, t in enumerate(texts):
            ids = tok_ids[ti]
            wins = [(jobs[j][1], outputs[j]) for j in range(len(jobs)) if jobs[j][0] == ti]
            if len(wins) == 1:
                emb, special = wins[0][1]
                content = [i for i, s in enumerate(special) if not s]
                token_id = [-1] * len(special)
                for pos, i in enumerate(content):
                    token_id[i] = ids[pos]
            else:
                # every token takes its embedding from the window where it is the most central
                best = [None] * len(ids)
                for wi, (start, (emb_w, special_w)) in enumerate(wins):
                    content_rows = [i for i, s in enumerate(special_w) if not s]
                    n = len(content_rows)
                    for pos, row in enumerate(content_rows):
                        centrality = min(pos, n - 1 - pos)
                        g = start + pos
                        if best[g] is None or centrality > best[g][0]:
                            best[g] = (centrality, wi, row)
                # keep the leading special tokens of the first window and the trailing
                # ones of the last window, so a 1-window text is scored exactly like bert_score
                first_emb, first_sp = wins[0][1]
                last_emb, last_sp = wins[-1][1]
                first_content = first_sp.index(0)
                last_content = len(last_sp) - 1 - last_sp[::-1].index(0)
                rows = [first_emb[i] for i in range(first_content)]
                rows += [wins[wi][1][0][row] for (_, wi, row) in best]
                rows += [last_emb[i] for i in range(last_content + 1, len(last_sp))]
                lead, trail = first_content, len(last_sp) - 1 - last_content
                emb = torch.stack(rows)
                token_id = [-1] * lead + list(ids) + [-1] * trail
            emb = emb / emb.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            result[t] = (emb, token_id)
        return result

    # -- scoring -------------------------------------------------------------------
    def _weights(self, token_id: list[int], idf: dict | None):
        torch = self._torch
        if idf is None:
            w = [0.0 if t < 0 else 1.0 for t in token_id]
        else:
            w = [0.0 if t < 0 else idf.get(t, idf["__default__"]) for t in token_id]
        return torch.tensor(w, device=self.device)

    def _idf(self, refs: list[str]) -> dict:
        counts = Counter()
        for r in refs:
            counts.update(set(self._ids(r)))
        m = len(refs)
        idf = {t: math.log((m + 1) / (c + 1)) for t, c in counts.items()}
        idf["__default__"] = math.log(m + 1)
        return idf

    def _pair(self, c, r, idf):
        emb_c, ids_c = c
        emb_r, ids_r = r
        sim = emb_c @ emb_r.T       # special tokens stay matchable (weight 0), as in bert_score
        wc, wr = self._weights(ids_c, idf), self._weights(ids_r, idf)
        if float(wc.sum()) == 0 or float(wr.sum()) == 0:
            return {"f1": 0.0, "precision": 0.0, "recall": 0.0}
        p = float((sim.max(dim=1).values * wc).sum() / wc.sum())
        r = float((sim.max(dim=0).values * wr).sum() / wr.sum())
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        scores = {"f1": 0.0 if math.isnan(f) else f, "precision": p, "recall": r}
        if self.baseline:
            scores = {k: (v - self.baseline[k]) / (1 - self.baseline[k]) for k, v in scores.items()}
        return scores

    def compare(self, candidates: list[str], references: list[str],
                options: dict[str, Any]) -> tuple[list[dict[str, float]], dict[str, Any]]:
        """One {f1, precision, recall} per (candidate, reference) pair, plus runtime info."""
        self.config = {**{k: self.config[k] for k in self.load_config},
                       **{k: self.opt(options, k, v) for k, v in self.request_config.items()}}
        self.overlap = max(0, min(int(self.config["window_overlap"]), self.window // 2))
        self.baseline = self._load_baseline() if self.config["rescale_with_baseline"] else None
        self._truncated = 0
        refs = sorted(set(references))
        cands = sorted(set(candidates), key=len, reverse=True)
        idf = self._idf(options.get("_idf_refs", refs)) if self.config["idf"] else None
        ref_emb = self._embed(refs)
        by_cand: dict[str, list[int]] = {}
        for i, c in enumerate(candidates):
            by_cand.setdefault(c, []).append(i)
        out = [None] * len(candidates)
        chunk = max(1, int(self.config["candidate_chunk"]))
        for s in range(0, len(cands), chunk):
            part = cands[s:s + chunk]
            cand_emb = self._embed(part)
            for c in part:
                for i in by_cand[c]:
                    out[i] = self._pair(cand_emb[c], ref_emb[references[i]], idf)
            del cand_emb
        info = {"model_type": self.config["model_type"], "num_layers": self.num_layers, "max_length": self.max_len,
                "device": self.device, "baseline": self.baseline, "truncated": self._truncated}
        return out, info

    def close(self) -> None:
        if hasattr(self, "model"):
            del self.model
            if self.device.startswith("cuda"):
                self._torch.cuda.empty_cache()
