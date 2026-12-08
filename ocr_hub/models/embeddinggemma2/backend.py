"""Text embeddings with google/embeddinggemma-2 (sentence-transformers), served on /v1/embeddings.

Used by ocr-bench's `compare.py` (metric `embeddinggemma2`). Embeddings are mask-aware
mean pooled and L2-normalised (768 dims, 8K-token context).

CLI options:  model_id=google/embeddinggemma-2  revision=...  device=cpu|cuda|mps  dtype=float32|bfloat16|float16
              max_seq_length=8192
Per request:  prompt_name=STS (null = no task prefix)  batch_size=8
              truncate_dim=512|256|128 (Matryoshka; also the OpenAI `dimensions` field)
"""

from __future__ import annotations

from typing import Any

from ocrserve import Backend


class EmbeddingGemmaBackend(Backend):
    name = "embeddinggemma2"

    def load(self) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        self.model_id = self.options.get("model_id", "google/embeddinggemma-2")
        device = self.options.get("device") or (
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        # bf16 on CPU is slow and less precise
        auto = "bfloat16" if device.startswith("cuda") and torch.cuda.is_bf16_supported() else "float32"
        self.device, self.dtype = device, self.options.get("dtype") or auto
        self.model = SentenceTransformer(self.model_id, revision=self.options.get("revision"), device=device,
                                         model_kwargs={"dtype": getattr(torch, self.dtype)})
        if self.options.get("max_seq_length"):
            self.model.max_seq_length = int(self.options["max_seq_length"])

    def _count_truncated(self, texts: list[str]) -> int:
        tok = getattr(self.model, "tokenizer", None)
        tok = getattr(tok, "tokenizer", tok)   # processors wrap the text tokenizer
        try:
            return sum(1 for t in texts
                       if len(tok(t, add_special_tokens=True)["input_ids"]) > self.model.max_seq_length)
        except Exception:  # noqa: BLE001
            return 0

    def embed(self, texts: list[str], options: dict[str, Any]) -> tuple[list[list[float]], dict[str, Any]]:
        import numpy as np

        prompts = self.model.prompts or {}
        prompt_name = self.opt(options, "prompt_name", "STS")   # symmetric similarity prompt
        if prompt_name and prompt_name not in prompts:
            raise ValueError(f"prompt '{prompt_name}' unknown to {self.model_id} (known: {', '.join(prompts)})")
        emb = self.model.encode(texts, prompt_name=prompt_name or None,
                                batch_size=int(self.opt(options, "batch_size", 8)),
                                normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        emb = np.asarray(emb, dtype=np.float32)
        dim = self.opt(options, "truncate_dim")
        if dim:   # Matryoshka: keep the first dims, then re-normalise
            emb = emb[:, :int(dim)]
            emb /= np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
        info = {"model_id": self.model_id, "device": self.device, "dtype": self.dtype,
                "prompt": prompts.get(prompt_name) if prompt_name else None,
                "max_seq_length": self.model.max_seq_length, "truncated": self._count_truncated(texts)}
        return emb.tolist(), info
