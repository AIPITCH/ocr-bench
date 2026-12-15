"""OpenAI-compatible HTTP shell around a Backend.

Routes
  GET  /health                 200 when the model is loaded (llama-swap waits on it)
  GET  /v1/models              lists this single model
  POST /v1/chat/completions    images / PDFs in message content -> OCR text as the reply
  POST /v1/embeddings          texts -> vectors (embedding backends only)
  POST /v1/compare             candidate / reference texts -> scores (comparison backends only)
                               reach it through llama-swap at /upstream/<model-id>/v1/compare
  POST /v1/ocr                 native multipart endpoint (files=..., options='{"format":"json"}')
                               reach it through llama-swap at /upstream/<model-id>/v1/ocr
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from .backend import Backend, InputDoc, OCRResult
from .inputs import InputError, parse_messages, sniff_mime

log = logging.getLogger("ocrserve")


def _result_payload(res: OCRResult) -> dict[str, Any]:
    return {"pages": [asdict(p) for p in res.pages]}


def create_app(backend: Backend, model_id: str, max_concurrency: int = 1) -> FastAPI:
    state = {"status": "loading", "error": None}
    # Most HF models are not thread-safe: serialize by default.
    sem = asyncio.Semaphore(max_concurrency)

    def _load() -> None:
        t0 = time.time()
        try:
            backend.load()
            state["workers"] = min(max_concurrency, len(getattr(backend, "workers", [backend])))
            state["status"] = "ok"
            log.info("model %s loaded in %.1fs", model_id, time.time() - t0)
        except Exception as e:
            state["status"], state["error"] = "error", f"{type(e).__name__}: {e}"
            log.error("model load failed:\n%s", traceback.format_exc())
            # Exit so llama-swap reports the failure now instead of waiting for
            # healthCheckTimeout. Set OCRSERVE_KEEP_ALIVE_ON_ERROR=1 to debug /health.
            if os.environ.get("OCRSERVE_KEEP_ALIVE_ON_ERROR") != "1":
                os._exit(1)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Load in a thread: the port opens immediately and /health answers 503
        # until weights are ready; llama-swap holds requests until then.
        threading.Thread(target=_load, daemon=True).start()
        yield
        backend.close()

    app = FastAPI(title=f"ocrserve - {model_id}", lifespan=lifespan)

    @app.get("/health")
    async def health():
        code = {"ok": 200, "loading": 503, "error": 500}[state["status"]]
        return JSONResponse(state, status_code=code)

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_id, "object": "model", "created": 0, "owned_by": "ocrserve"}]}

    async def _call(fn, *args):
        if state["status"] != "ok":
            raise HTTPException(503, f"model not ready: {state['status']} {state['error'] or ''}")
        async with sem:
            try:
                return await run_in_threadpool(fn, *args)
            except NotImplementedError as e:
                raise HTTPException(501, f"{model_id} does not support this endpoint") from e
            except (ValueError, InputError) as e:
                raise HTTPException(400, str(e)) from e
            except Exception as e:
                log.error("inference failed:\n%s", traceback.format_exc())
                raise HTTPException(500, f"{type(e).__name__}: {e}") from e

    async def _run(docs: list[InputDoc], prompt: str | None, options: dict[str, Any]) -> OCRResult:
        if not backend.accepts_pdf and any(d.is_pdf for d in docs):
            # Backend wants images only: the core rasterizes PDFs for it.
            docs = _rasterize(docs, int(backend.opt(options, "dpi", 200)))
        return await _call(backend.ocr, docs, prompt or backend.default_prompt, options)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        try:
            docs, prompt = parse_messages(body.get("messages") or [])
        except InputError as e:
            raise HTTPException(400, str(e)) from e
        options = dict(body.get("ocr_options") or {})
        if body.get("max_tokens") or body.get("max_completion_tokens"):
            options.setdefault("max_new_tokens", body.get("max_completion_tokens") or body.get("max_tokens"))
        if isinstance(body.get("response_format"), dict) and body["response_format"].get("type") == "json_object":
            options.setdefault("format", "json")

        res = await _run(docs, prompt, options)
        text = res.joined()
        rid, created = f"chatcmpl-{uuid.uuid4().hex}", int(time.time())
        usage = res.usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        if body.get("stream"):
            # OCR is not token-streamed; send the whole answer as one chunk so
            # chat UIs (Open WebUI, etc.) that always stream still work.
            def chunk(delta: dict, finish: str | None) -> str:
                c = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                     "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                return f"data: {json.dumps(c, ensure_ascii=False)}\n\n"

            def gen():
                yield chunk({"role": "assistant"}, None)
                yield chunk({"content": text}, None)
                yield chunk({}, "stop")
                yield "data: [DONE]\n\n"

            return StreamingResponse(gen(), media_type="text/event-stream")

        return {
            "id": rid, "object": "chat.completion", "created": created, "model": model_id,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": text}}],
            "usage": usage,
            # Non-standard but harmless: structured per-page output (boxes, blocks...).
            # In the openai SDK: resp.model_extra["ocr"]
            "ocr": _result_payload(res),
        }

    @app.post("/v1/embeddings")
    async def embeddings(request: Request):
        body = await request.json()
        texts = body.get("input")
        texts = [texts] if isinstance(texts, str) else texts
        if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
            raise HTTPException(400, "input must be a string or a non-empty list of strings")
        options = dict(body.get("ocr_options") or {})
        if body.get("dimensions"):
            options.setdefault("truncate_dim", body["dimensions"])
        vectors, info = await _call(backend.embed, texts, options)
        return {
            "object": "list", "model": model_id,
            "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)],
            "usage": {"prompt_tokens": 0, "total_tokens": 0},
            "embedding_info": info,   # non-standard: backend-specific (model, device, truncated texts...)
        }

    @app.post("/v1/compare")
    async def compare(request: Request):
        body = await request.json()
        candidates, references = body.get("candidates"), body.get("references")
        if (not isinstance(candidates, list) or not isinstance(references, list) or not candidates
                or len(candidates) != len(references) or not all(isinstance(t, str) for t in candidates + references)):
            raise HTTPException(400, "candidates and references must be non-empty lists of strings of the same length")
        scores, info = await _call(backend.compare, candidates, references, dict(body.get("ocr_options") or {}))
        return {
            "object": "list", "model": model_id,
            "data": [{"object": "comparison", "index": i, **s} for i, s in enumerate(scores)],
            "comparison_info": info,   # non-standard: backend-specific (model, device, truncated texts...)
        }

    @app.post("/v1/ocr")
    async def ocr(files: list[UploadFile] = File(...), options: str = Form("{}"), prompt: str | None = Form(None)):
        try:
            opts = json.loads(options or "{}")
        except json.JSONDecodeError as e:
            raise HTTPException(400, f"options is not valid JSON: {e}") from e
        docs = []
        for f in files:
            data = await f.read()
            docs.append(InputDoc(data=data, mime=sniff_mime(data, f.content_type), filename=f.filename or "upload"))
        res = await _run(docs, prompt, opts)
        return {"model": model_id, "text": res.joined(), **_result_payload(res)}

    return app


def _rasterize(docs: list[InputDoc], dpi: int) -> list[InputDoc]:
    import io

    out = []
    for name, i, img in Backend.iter_images(docs, dpi=dpi):
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        out.append(InputDoc(buf.getvalue(), "image/png", f"{name}#p{i + 1}"))
    return out
