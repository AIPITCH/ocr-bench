"""Generic STR backend for Hugging Face VisionEncoderDecoder models (TrOCR family & co).

Works with any repo loadable by AutoImageProcessor/AutoTokenizer + VisionEncoderDecoderModel, e.g.
  microsoft/trocr-small-printed, microsoft/trocr-base-handwritten,
  microsoft/trocr-large-str (scene text), and many fine-tunes on the Hub.
One process = one repo, so register several llama-swap entries with different
--opt model_id=... to expose several checkpoints from the same env.

Input: cropped text LINES or WORDS (that's what STR models expect).
Several images in one request are batched; the reply has one line per image.

CLI options:  model_id=microsoft/trocr-small-printed  device=cpu|cuda  dtype=float32
Per request:  num_beams=4  max_new_tokens=64
"""

from __future__ import annotations

from typing import Any

from ocrserve import Backend, InputDoc, OCRResult, Page


class TrOCRBackend(Backend):
    name = "trocr"

    def load(self) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoTokenizer, VisionEncoderDecoderModel

        self.torch = torch
        mid = self.options.get("model_id", "microsoft/trocr-small-printed")
        self.device = self.options.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        dtype = getattr(torch, self.options.get("dtype", "float32"))
        # Image processor + tokenizer separately: some repos ship no processor config.
        self.image_processor = AutoImageProcessor.from_pretrained(mid)
        self.tokenizer = AutoTokenizer.from_pretrained(mid)
        self.model = VisionEncoderDecoderModel.from_pretrained(mid, torch_dtype=dtype).to(self.device).eval()

    def ocr(self, docs: list[InputDoc], prompt: str | None, options: dict[str, Any]) -> OCRResult:
        items = list(self.iter_images(docs))
        images = [img for _, _, img in items]
        px = self.image_processor(images=images, return_tensors="pt").pixel_values.to(self.device, self.model.dtype)
        with self.torch.inference_mode():
            out = self.model.generate(
                px,
                num_beams=int(self.opt(options, "num_beams", 4)),
                max_new_tokens=int(self.opt(options, "max_new_tokens", 64)),
            )
        texts = self.tokenizer.batch_decode(out, skip_special_tokens=True)
        pages = [Page(text=t.strip(), index=i, source=n) for (n, i, _), t in zip(items, texts)]
        return OCRResult(pages=pages, text="\n".join(p.text for p in pages))
