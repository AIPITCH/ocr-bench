"""Ai2 Molmo3-8B: prompted image-to-text, one image or PDF page at a time."""

import logging
import os

from ocrserve import Backend, InputDoc, OCRResult, Page


class Molmo3Backend(Backend):
    name = "molmo3-8b"
    default_prompt = "Transcribe all visible text in reading order. Return only the transcription."

    def load(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        model_id = self.options.get("model_id") or os.environ.get("MOLMO3_MODEL_ID") or "allenai/Molmo3-8B"
        device = self.options.get("device", "auto")
        dtype = torch.float32
        if device != "cpu" and torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        elif device == "auto":
            device = "cpu"
            logging.warning("Molmo3: CUDA unavailable (torch %s, CUDA build %s); using CPU float32",
                            torch.__version__, torch.version.cuda)
        if device == "auto":
            # one whole copy on the GPU with most free memory; split only if none fits
            free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
            best = max(range(len(free)), key=free.__getitem__)
            need = float(self.options.get("min_free_gb", 20)) * 2**30
            device = f"cuda:{best}" if free[best] >= need else "split"
            logging.info("Molmo3: free GPU memory %s GiB",
                         [round(f / 2**30, 1) for f in free])
        # Hub kernels (Liger/Triton) may fail when layers sit on different GPUs
        split = device == "split"
        logging.info("Loading %s: device_map=%s, dtype=%s, visible GPUs=%s, hub kernels=%s",
                     model_id, device, dtype, torch.cuda.device_count(), not split)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=dtype, device_map="auto" if split else device, use_kernels=not split).eval()
        logging.info("Molmo3 loaded: %s", getattr(self.model, "hf_device_map", self.model.device))

    def ocr(self, docs: list[InputDoc], prompt: str | None, options: dict) -> OCRResult:
        import torch

        max_new = int(self.opt(options, "max_new_tokens", 4096))
        dpi = int(self.opt(options, "dpi", 200))
        if max_new <= 0 or dpi <= 0:
            raise ValueError("max_new_tokens and dpi must be positive")

        pages = []
        with torch.inference_mode():
            for name, i, image in self.iter_images(docs, dpi=dpi):
                messages = [{"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt or self.default_prompt},
                ]}]
                inputs = self.processor.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
                ).to(self.model.device)
                output = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                                             return_dict_in_generate=True)
                ids = output.sequences[0, inputs["input_ids"].shape[1]:]
                text = self.processor.decode(ids, skip_special_tokens=True)
                pages.append(Page(text=text, index=i, source=name))
        return OCRResult(pages=pages)
