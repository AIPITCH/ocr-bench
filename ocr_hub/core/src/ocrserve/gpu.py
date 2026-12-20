"""One independent model process per visible CUDA device."""

import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, wait
from queue import Queue

from .backend import Backend, OCRResult


def gpu_backend(backend):
    # Molmo3 uses Accelerate to place one model across visible GPUs by default.
    if backend.name == "molmo3-8b" and backend.options.get("device", "auto") == "auto":
        return backend
    gpu = str(backend.options.get("gpu", "auto")).lower()
    if backend.options.get("device", "auto") not in ("auto", "cuda") or gpu in ("false", "no", "0"):
        return backend
    if backend.name == "spice":
        try:
            import cupy
            count = cupy.cuda.runtime.getDeviceCount()
        except (ImportError, OSError, RuntimeError):
            return backend
    elif backend.name in ("easyocr", "trocr", "teleocr", "unlimited-ocr", "molmo3-8b", "embeddinggemma2", "bertscore"):
        import torch
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    else:
        return backend
    if count < 2:
        return backend
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",")[:count] if visible else list(range(count))
    return GPUBackend(backend, devices)


def _load(backend, device):
    global model
    # Some models use .cuda() internally, so isolate them before importing torch.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device).strip()
    model = backend
    model.load()


def _call(method, *args):
    return getattr(model, method)(*args)


class GPUBackend(Backend):
    def __init__(self, backend, devices):
        super().__init__(**backend.options)
        self.backend, self.name, self.devices = backend, backend.name, devices
        self.workers = []
        self.available = Queue()

    def load(self):
        pending = []
        for device in self.devices:
            pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
            future = pool.submit(_load, self.backend, device)
            pending.append((device, pool, future))
            # Avoid concurrent first downloads of EasyOCR weights or WordNet.
            if self.name in ("easyocr", "spice") and len(pending) == 1:
                wait([future])
        for device, pool, future in pending:
            try:
                future.result()
            except Exception:
                logging.exception("Cannot load %s on GPU %s", self.name, device)
                pool.shutdown()
                continue
            self.workers.append(pool)
            self.available.put(pool)
        if not self.workers:
            raise RuntimeError("No GPU could load {}".format(self.name))

    def _submit(self, method, *args):
        pool = self.available.get()
        try:
            job = pool.submit(_call, method, *args)
        except Exception:
            self.available.put(pool)
            raise
        job.add_done_callback(lambda _: self.available.put(pool))
        return job

    def ocr(self, docs, prompt, options):
        jobs = [self._submit("ocr", [doc], prompt, options) for doc in docs]
        results = [job.result() for job in jobs]
        if len(results) == 1:
            return results[0]
        pages = [page for result in results for page in result.pages]
        text = "\n".join(r.text for r in results) if all(r.text is not None for r in results) else None
        return OCRResult(pages=pages, text=text)

    def _batch(self, method, options, *inputs):
        # Stripe similarly sized texts across GPUs, then restore input order.
        size = len(inputs[0])
        n = min(size, len(self.workers))
        jobs = [self._submit(method, *(x[i::n] for x in inputs), options) for i in range(n)]
        output = [None] * size
        truncated, tuples = 0, {"candidates": 0, "references": 0}
        for i, job in enumerate(jobs):
            output[i::n], info = job.result()
            truncated += info.get("truncated", 0)
            for key in tuples:
                tuples[key] += info.get("tuples", {}).get(key, 0)
        if "tuples" in info:
            info["tuples"] = tuples
        return output, {**info, "device": "cuda", "gpu_count": n, "truncated": truncated}

    def embed(self, texts, options):
        return self._batch("embed", options, texts)

    def compare(self, candidates, references, options):
        if self.name == "bertscore" and self.opt(options, "idf", False):
            options = {**options, "_idf_refs": sorted(set(references))}
        return self._batch("compare", options, candidates, references)

    def close(self):
        for pool in self.workers:
            pool.shutdown()
