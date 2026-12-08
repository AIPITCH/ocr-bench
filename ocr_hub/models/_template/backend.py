"""Template: copy this folder to models/<your-model>/ and fill in load() / ocr().

Rules of thumb
  * Import heavy libraries inside load(), not at module top.
  * Read model settings from self.options (CLI --opt KEY=VALUE).
  * Read per-request settings with self.opt(options, "key", default)
    (request `ocr_options` > CLI --opt > default).
  * Raise ValueError for bad user input (-> HTTP 400).
  * Set accepts_pdf = True only if the library reads PDFs itself; otherwise
    the core renders PDF pages to images for you (self.iter_images).
"""

from __future__ import annotations

from typing import Any

from ocrserve import Backend, InputDoc, OCRResult, Page


class MyBackend(Backend):
    name = "my-ocr"
    accepts_pdf = False
    default_prompt = None  # e.g. "Extract all text as markdown." for chat VLMs

    def load(self) -> None:
        model_id = self.options.get("model_id", "org/repo")
        # from transformers import AutoProcessor, AutoModelForImageTextToText
        # self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        # self.model = AutoModelForImageTextToText.from_pretrained(model_id, ...).eval().to("cuda")
        raise NotImplementedError(f"load {model_id}")

    def ocr(self, docs: list[InputDoc], prompt: str | None, options: dict[str, Any]) -> OCRResult:
        pages = []
        for filename, index, image in self.iter_images(docs, dpi=int(self.opt(options, "dpi", 200))):
            text = "..."  # run the model on `image` (PIL RGB) with `prompt`
            pages.append(Page(text=text, index=index, source=filename))
        return OCRResult(pages=pages)
