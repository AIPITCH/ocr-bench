"""EasyOCR (JaidedAI/EasyOCR): CRAFT text detection + CRNN recognition, 80+ languages.

CLI options (--opt KEY=VALUE):
  langs=en          default language list, comma separated EasyOCR codes (e.g. fr,de,en);
                    all must share one recognizer (script), most accept `en` as well
  gpu=auto          auto | true | false   (auto = CUDA if available)
  model_dir=...     weights folder (default ~/.EasyOCR/model, downloaded on first use)
Per request (`ocr_options`), defaults overridable with --opt:
  langs=...         as above (one reader per language list is kept loaded)
  format=text       text | json   (json = lines + boxes + confidences in `ocr.pages[].extra`)
  paragraph=false   merge lines into paragraphs (EasyOCR `paragraph`, no confidences)
  decoder=greedy    greedy | beamsearch | wordbeamsearch
  beam_width=5      for the beam search decoders
  min_conf=0        drop detections below this confidence
  dpi=200           PDF render resolution
"""

from __future__ import annotations

from typing import Any

from ocrserve import Backend, InputDoc, OCRResult, Page


class EasyOCRBackend(Backend):
    name = "easyocr"

    def load(self) -> None:
        import easyocr
        import numpy as np
        import torch

        self._easyocr, self._np = easyocr, np
        gpu = str(self.options.get("gpu", "auto")).lower()
        self.gpu = torch.cuda.is_available() if gpu == "auto" else gpu in ("1", "true", "yes")
        self._readers: dict[tuple, Any] = {}
        self._reader({})  # load default weights now so /health means "ready"

    def _langs(self, options: dict[str, Any]) -> tuple:
        langs = self.opt(options, "langs", "en")
        return tuple(langs.split(",") if isinstance(langs, str) else langs)

    def _reader(self, options: dict[str, Any]):
        key = self._langs(options)
        reader = self._readers.get(key)
        if reader is None:
            try:
                reader = self._easyocr.Reader(list(key), gpu=self.gpu, verbose=False,
                                              model_storage_directory=self.options.get("model_dir"))
            except ValueError as e:  # unknown / incompatible languages -> HTTP 400
                raise ValueError(f"langs={','.join(key)}: {' '.join(map(str, e.args))}") from e
            if len(self._readers) >= 4:  # small models, but don't grow forever
                self._readers.pop(next(iter(self._readers)))
            self._readers[key] = reader
        return reader

    @staticmethod
    def _lines(items: list[dict]) -> list[list[dict]]:
        # EasyOCR returns word/phrase boxes: group the ones sharing a row, left to right
        rows: list[list[dict]] = []
        for it in sorted(items, key=lambda it: it["bbox"][1]):
            cy = (it["bbox"][1] + it["bbox"][3]) / 2
            if rows and rows[-1][0]["bbox"][1] <= cy <= rows[-1][0]["bbox"][3]:
                rows[-1].append(it)
            else:
                rows.append([it])
        return [sorted(row, key=lambda it: it["bbox"][0]) for row in rows]

    def ocr(self, docs: list[InputDoc], prompt: str | None, options: dict[str, Any]) -> OCRResult:
        reader = self._reader(options)
        fmt = self.opt(options, "format", "text")
        paragraph = str(self.opt(options, "paragraph", False)).lower() in ("1", "true", "yes")
        min_conf = float(self.opt(options, "min_conf", 0))
        pages: list[Page] = []
        for name, i, img in self.iter_images(docs, dpi=int(self.opt(options, "dpi", 200))):
            res = reader.readtext(self._np.array(img), paragraph=paragraph,
                                  decoder=self.opt(options, "decoder", "greedy"),
                                  beamWidth=int(self.opt(options, "beam_width", 5)))
            items = []
            for r in res:
                conf = float(r[2]) if len(r) > 2 else None
                if conf is not None and conf < min_conf:
                    continue
                xs, ys = [float(p[0]) for p in r[0]], [float(p[1]) for p in r[0]]
                items.append({"text": r[1], "bbox": [min(xs), min(ys), max(xs), max(ys)],
                              "polygon": [[float(x), float(y)] for x, y in r[0]], "confidence": conf})
            text = "\n".join(" ".join(it["text"] for it in row) for row in self._lines(items))
            extra: dict[str, Any] = {"langs": list(self._langs(options)), "size": list(img.size)}
            if fmt == "json":
                extra["lines"] = items
            pages.append(Page(text=text, index=i, source=name, extra=extra))
        return OCRResult(pages=pages)
