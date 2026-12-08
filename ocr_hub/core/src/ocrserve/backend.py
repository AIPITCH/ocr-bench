"""The contract every model backend implements.

A backend lives in its own folder / virtualenv (models/<name>/backend.py) and
only has to implement `load()` and `ocr()`. Everything HTTP-related (OpenAI
compatible routes, input decoding, streaming, health checks) is handled by
`ocrserve.server`, so a new Hugging Face model is usually ~50 lines of code.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass
class InputDoc:
    """One file sent by the client: an image or a PDF."""

    data: bytes
    mime: str  # e.g. "image/png", "application/pdf"
    filename: str = "input"

    @property
    def is_pdf(self) -> bool:
        return self.mime == "application/pdf"

    @property
    def suffix(self) -> str:
        if self.is_pdf:
            return ".pdf"
        sub = self.mime.split("/", 1)[-1].lower()
        return "." + {"jpeg": "jpg", "svg+xml": "svg"}.get(sub, sub or "png")


@dataclass
class Page:
    """Result for one page / image. `extra` holds backend-specific data
    (boxes, layout blocks, confidences...) and is returned as-is."""

    text: str
    index: int = 0
    source: str | None = None  # file name the page came from
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class OCRResult:
    pages: list[Page]
    # Optional override for the final message content. Defaults to the pages
    # joined with a page separator.
    text: str | None = None
    usage: dict[str, int] | None = None

    def joined(self, sep: str = "\n\n---\n\n") -> str:
        if self.text is not None:
            return self.text
        return sep.join(p.text for p in self.pages)


class Backend:
    """Base class. Subclass it in models/<name>/backend.py.

    Class attributes you may override:
      name            default model id reported by /v1/models
      accepts_pdf     True if `ocr()` handles PDFs itself; otherwise the core
                      rasterizes PDFs to images (needs `ocrserve[pdf]`).
      default_prompt  used when the client sends no text part.
    """

    name: str = "ocr-model"
    accepts_pdf: bool = False
    default_prompt: str | None = None

    def __init__(self, **options: Any) -> None:
        # Options come from the CLI: `ocrserve ... --opt threads=4 --opt math=true`
        self.options = options

    # ---- to implement --------------------------------------------------
    def load(self) -> None:
        """Download / load weights. Called once at startup, before /health
        returns 200, so llama-swap waits for it."""

    def ocr(self, docs: list[InputDoc], prompt: str | None, options: dict[str, Any]) -> OCRResult:
        """Run OCR. `options` = per-request `ocr_options` from the client
        (merged over CLI options). Runs in a worker thread, serialized."""
        raise NotImplementedError

    def embed(self, texts: list[str], options: dict[str, Any]) -> tuple[list[list[float]], dict[str, Any]]:
        """Embedding models only: one vector per text, plus backend-specific info
        returned as-is (`embedding_info`). Serves /v1/embeddings."""
        raise NotImplementedError

    def compare(self, candidates: list[str], references: list[str],
                options: dict[str, Any]) -> tuple[list[dict[str, float]], dict[str, Any]]:
        """Comparison models only: one dict of scores per (candidate, reference) pair, plus
        backend-specific info returned as-is (`comparison_info`). Serves /v1/compare."""
        raise NotImplementedError

    def close(self) -> None:
        """Free resources on shutdown (optional)."""

    # ---- helpers available to every backend ----------------------------
    def opt(self, options: dict[str, Any], key: str, default: Any = None) -> Any:
        """Per-request option > CLI option > default."""
        if key in options:
            return options[key]
        return self.options.get(key, default)

    @staticmethod
    def iter_images(docs: list[InputDoc], dpi: int = 200) -> Iterator[tuple[str, int, "Image.Image"]]:
        """Yield (filename, page_index, PIL.Image RGB) for every page of every doc.
        PDFs are rendered with pypdfium2, multi-frame TIFFs are split."""
        from PIL import Image, ImageSequence

        for doc in docs:
            if doc.is_pdf:
                try:
                    import pypdfium2 as pdfium
                except ImportError as e:  # pragma: no cover
                    raise RuntimeError("PDF input needs `pypdfium2` in this model's env (ocrserve[pdf]).") from e
                pdf = pdfium.PdfDocument(doc.data)
                try:
                    for i in range(len(pdf)):
                        page = pdf[i]
                        img = page.render(scale=dpi / 72).to_pil().convert("RGB")
                        page.close()
                        yield doc.filename, i, img
                finally:
                    pdf.close()
            else:
                img = Image.open(io.BytesIO(doc.data))
                for i, frame in enumerate(ImageSequence.Iterator(img)):
                    yield doc.filename, i, frame.convert("RGB")
