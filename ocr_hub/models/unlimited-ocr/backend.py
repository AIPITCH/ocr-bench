"""Baidu Unlimited-OCR and Unlimited-OCR-2 (separate Transformers environments)."""

from pathlib import Path
from tempfile import TemporaryDirectory

from ocrserve import Backend, InputDoc, OCRResult, Page


class UnlimitedOCRBackend(Backend):
    name = "unlimited-ocr"

    def load(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        model_id = self.options.get("model_id", "baidu/Unlimited-OCR")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            model_id, trust_remote_code=True, use_safetensors=True, torch_dtype=torch.bfloat16,
        ).eval().cuda()

    def ocr(self, docs: list[InputDoc], prompt: str | None, options: dict) -> OCRResult:
        # Supply only image markers when the user sends no text.
        v2 = self.options.get("version") == 2
        marker = "<PAGE><image>" if v2 else "<image>"
        prompt = prompt or ""
        if "<image>" not in prompt:
            prompt = marker + prompt

        max_new = int(self.opt(options, "max_new_tokens", 4096))
        if max_new <= 0:
            raise ValueError("max_new_tokens must be positive")
        generation = {}
        if v2:
            parsing = prompt.removeprefix(marker).strip() == "Multi page parsing."
            generation = dict(max_new_tokens=max_new, page_count_guard=parsing)
        else:
            # v1 infer only exposes max_length (input + output). Workers run one request at a time.
            self.model.generation_config.max_new_tokens = max_new

        pages = []
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "page.png"
            for name, i, image in self.iter_images(docs, dpi=int(self.opt(options, "dpi", 200))):
                image.save(path)
                text = self.model.infer(self.tokenizer, prompt=prompt, image_file=str(path),
                                        output_path=tmp, eval_mode=True, **generation)
                pages.append(Page(text=text, index=i, source=name))
        return OCRResult(pages=pages)
