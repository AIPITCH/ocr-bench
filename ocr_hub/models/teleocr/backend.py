"""TeleOCR (XingChen-AGI/TeleOCR, a Qwen2.5-VL-based 1.2B document parser).

Two-stage pipeline from the authors' package:
  1. layout:  page resized to 1036x1036 -> reading-ordered blocks <box><label><angle>
  2. extract: every block is cropped, de-rotated and read with its type-specific
              prompt (text / table->OTSL->HTML / formula->LaTeX / code / seal / chart)

CLI options (--opt KEY=VALUE):
  model_id=XingChen-AGI/TeleOCR   HF repo or local path
  engine=transformers             transformers | vllm   (vllm = in-process vllm.LLM, much faster)
  device=cuda                     cuda | cpu            (transformers engine)
  dtype=bfloat16                  bfloat16 | float16 | float32
  attn=sdpa                       sdpa | flash_attention_2 | eager
  gpu_memory_utilization=0.5      vllm engine only
  max_model_len=16384             vllm engine only
Per request (`ocr_options`), defaults can also be set as CLI options:
  layout_mode=Detection           Detection (flat pages / scans) | Segmentation (photos, curved
                                  pages) | Region (skip layout, whole image is ONE block)
  task=text                       Region mode: text | table | equation | code | seal | char
  drop_paratext=true              drop headers, footers, page numbers, margin notes
  format=md                       md | json (json adds the block list in `ocr.pages[].extra`)
  max_new_tokens=2048             generation cap per layout pass and per region
"""

from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any

from ocrserve import Backend, InputDoc, OCRResult, Page

PARATEXT = {"header", "footer", "page_number", "aside_text", "page_footnote", "unknown"}
CAPTIONS = {"table_caption", "image_caption", "code_caption", "table_footnote", "image_footnote"}
CODE_LANG_RE = re.compile(r"^\s*<_([A-Za-z0-9+#._\- ]+)_>\s*")
TASK_ALIASES = {"formula": "equation", "chart": "char", "figure": "char"}


class TeleOCRBackend(Backend):
    name = "teleocr"
    accepts_pdf = False  # the core rasterizes PDFs (pypdfium2) into page images

    def load(self) -> None:
        from TeleOCR.vlm_utils.TeleOCR_client import (
            DEFAULT_PROMPTS, DEFAULT_SAMPLING_PARAMS, LAYOUT_PROMPTS, TeleOCRClient,
        )
        from TeleOCR.vlm_utils.post_process.otsl2html import convert_otsl_to_html
        from TeleOCR.vlm_utils.structs import ContentBlock
        from TeleOCR.vlm_utils.vlm_client import SamplingParams

        self.P, self.SP, self.LP = DEFAULT_PROMPTS, DEFAULT_SAMPLING_PARAMS, LAYOUT_PROMPTS
        self.ContentBlock, self.SamplingParams, self.otsl2html = ContentBlock, SamplingParams, convert_otsl_to_html

        model_id = self.options.get("model_id", "XingChen-AGI/TeleOCR")
        engine = self.options.get("engine", "transformers")
        common = dict(prompts=DEFAULT_PROMPTS, sampling_params=DEFAULT_SAMPLING_PARAMS, use_tqdm=False)

        if engine == "vllm":
            import vllm

            llm = vllm.LLM(
                model=model_id, trust_remote_code=True,
                gpu_memory_utilization=float(self.options.get("gpu_memory_utilization", 0.5)),
                max_model_len=int(self.options.get("max_model_len", 16384)),
            )
            self.client = TeleOCRClient(backend="vllm-engine", vllm_llm=llm, **common)
        else:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            device = self.options.get("device", "cuda" if torch.cuda.is_available() else "cpu")
            dtype = getattr(torch, self.options.get("dtype", "bfloat16"))
            processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True, use_fast=True)
            model = AutoModelForImageTextToText.from_pretrained(
                model_id, trust_remote_code=True, torch_dtype=dtype,
                attn_implementation=self.options.get("attn", "sdpa"),
            ).eval().to(device)
            self.client = TeleOCRClient(backend="transformers", model=model, processor=processor,
                                        batch_size=0, **common)

    # ------------------------------------------------------------------
    def _params(self, task: str, max_new_tokens: int):
        base = self.SP.get(task) or self.SP["default"]
        fields = asdict(base)
        fields["max_new_tokens"] = int(max_new_tokens)
        return self.SamplingParams(**fields)

    def _page(self, image, options: dict[str, Any]) -> list:
        helper, vlm = self.client.helper, self.client.client
        mode = self.opt(options, "layout_mode", "Detection")
        max_new = int(self.opt(options, "max_new_tokens", 2048))

        if mode == "Region":  # whole image = one block (table crop, formula, word/line, seal...)
            task = str(self.opt(options, "task", "text")).lower()
            task = TASK_ALIASES.get(task, task)
            if task not in self.P:
                raise ValueError(f"unknown task {task!r}; use one of {sorted(self.P)}")
            out = vlm.predict(helper.resize_by_need(image), self.P[task], self._params(task, max_new))
            block = self.ContentBlock(type=task if task in ("text", "table", "equation", "code", "seal", "char") else "text",
                                      bbox=[[0.0, 0.0], [1.0, 1.0]], content=out)
            return helper.post_process([block]) or [block]

        if mode not in self.LP:
            raise ValueError("layout_mode must be Detection, Segmentation or Region")
        raw = vlm.predict(helper.prepare_for_layout(image), self.LP[mode], self._params("layout", max_new))
        blocks = helper.parse_layout_output(raw)
        if not blocks:
            return []
        crops, prompts, _, idx = helper.prepare_for_extract(image, blocks)
        if crops:
            params = [self._params(blocks[i].type, max_new) for i in idx]
            for i, out in zip(idx, vlm.batch_predict(crops, prompts, params)):
                blocks[i].content = out
        return helper.post_process(blocks)

    def _markdown(self, blocks: list, drop_paratext: bool) -> str:
        parts, n_fig = [], 0
        for b in blocks:
            t, c = b.type, (b.content or "").strip()
            if drop_paratext and t in PARATEXT:
                continue
            if t == "image":
                n_fig += 1
                parts.append(f"![figure {n_fig}](figure_{n_fig})")
            elif not c:
                continue
            elif t == "title":
                parts.append(f"## {c}")
            elif t == "char":
                parts.append(self.otsl2html(c) or c)
            elif t in ("code", "algorithm"):
                m = CODE_LANG_RE.match(c)
                lang = m.group(1).strip().lower().replace(" ", "") if m else ""
                parts.append(f"```{lang}\n{c[m.end():] if m else c}\n```")
            elif t in CAPTIONS:
                parts.append(f"_{c}_")
            elif t == "seal":
                parts.append(f"**[seal]** {c}")
            else:  # text, table (already HTML), equation, list, ref_text...
                parts.append(c)
        return "\n\n".join(parts).strip()

    def ocr(self, docs: list[InputDoc], prompt: str | None, options: dict[str, Any]) -> OCRResult:
        drop = bool(self.opt(options, "drop_paratext", True))
        fmt = self.opt(options, "format", "md")
        pages = []
        for name, i, image in self.iter_images(docs, dpi=int(self.opt(options, "dpi", 200))):
            blocks = self._page(image, options)
            extra = {"blocks": [dict(b) for b in blocks]} if fmt == "json" else {}
            pages.append(Page(text=self._markdown(blocks, drop), index=i, source=name, extra=extra))
        return OCRResult(pages=pages)
