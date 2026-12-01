"""Indra OCR (datalab-to/indra-ocr): CPU-only ONNX pipeline, PDFs and images -> markdown.

CLI options (--opt KEY=VALUE), also overridable per request via `ocr_options`:
  threads=4         ONNX threads for this process
  mode=auto         auto | ocr | text   (text layer handling for PDFs)
  math=false        LaTeX for math lines (downloads extra models)
  furniture=false   keep page headers / footers in markdown
  image_ocr=true    OCR text inside images on text-layer pages
  dpi=200           PDF render resolution
  model_dir=...     local model folder (default: download from the Hub)
Per request only:
  format=md         md | text | json   (json = lines + boxes + blocks in `ocr.pages[].extra`)
  max_pages=0       0 = all
  password=...      for encrypted PDFs
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import asdict
from typing import Any

from ocrserve import Backend, InputDoc, OCRResult, Page

LOAD_KEYS = ("mode", "math", "furniture", "image_ocr", "dpi")


class IndraBackend(Backend):
    name = "indra-ocr"
    accepts_pdf = True  # indra reads PDF text layers itself, don't rasterize

    def load(self) -> None:
        import indra_ocr

        self._indra = indra_ocr
        self._converters: dict[tuple, Any] = {}
        self._converter({})  # load default weights now so /health means "ready"

    def _converter(self, options: dict[str, Any]):
        key = tuple(self.opt(options, k, d) for k, d in zip(LOAD_KEYS, ("auto", False, False, True, 200)))
        conv = self._converters.get(key)
        if conv is None:
            mode, math, furniture, image_ocr, dpi = key
            conv = self._indra.load(
                path=self.options.get("model_dir") or os.environ.get("INDRA_OCR_MODEL_DIR"),
                threads=int(self.options.get("threads", 4)),
                mode=mode, math=bool(math), furniture=bool(furniture),
                image_ocr=bool(image_ocr), dpi=float(dpi),
            )
            if len(self._converters) >= 4:  # tiny models, but don't grow forever
                self._converters.pop(next(iter(self._converters)))
            self._converters[key] = conv
        return conv

    def ocr(self, docs: list[InputDoc], prompt: str | None, options: dict[str, Any]) -> OCRResult:
        conv = self._converter(options)
        fmt = self.opt(options, "format", "md")
        pages: list[Page] = []
        for doc in docs:
            # indra decides PDF vs image from the bytes; it wants a path.
            with tempfile.NamedTemporaryFile(suffix=doc.suffix) as tmp:
                tmp.write(doc.data)
                tmp.flush()
                try:
                    it = conv.convert(tmp.name, max_pages=int(options.get("max_pages", 0)),
                                      password=options.get("password"))
                    for i, p in it:
                        if fmt == "text":
                            text = p.text
                        else:
                            text = p.markdown if p.markdown is not None else p.text
                        extra: dict[str, Any] = {"source": p.source, "note": p.note,
                                                 "timings": p.timings}
                        if fmt == "json":
                            extra.update(lines=[asdict(ln) for ln in p.lines], blocks=p.blocks,
                                         rotation=p.rotation, skew=p.skew, vertical=p.vertical)
                        pages.append(Page(text=text, index=i, source=doc.filename, extra=extra))
                except self._indra.InputError as e:
                    raise ValueError(str(e)) from e
        return OCRResult(pages=pages)
