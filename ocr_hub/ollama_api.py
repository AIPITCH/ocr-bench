#!/usr/bin/env python3
"""Ollama-style model listing in front of llama-swap (stdlib only, no venv needed).

    python3 ollama_api.py                         # listen 127.0.0.1:11435
    python3 ollama_api.py --listen 127.0.0.1:11435 --upstream http://127.0.0.1:8080

Routes
  GET  /              "Ollama is running"  (Ollama reachability probe)
  GET  /api/version   {"version": ...}
  GET  /api/tags      llama-swap's /v1/models, in Ollama's /api/tags shape
  *    anything else  forwarded unchanged to llama-swap (/v1/..., /upstream/..., /running, /unload)

So a client only needs this one URL: list models the Ollama way, run them the
OpenAI way (/v1/chat/completions).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VERSION = "0.1.0-ocr_hub"
HOP_BY_HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade",
              "proxy-authorization", "proxy-authenticate", "host", "content-length"}


def to_ollama(m: dict) -> dict:
    mid = m["id"]
    family, _, tag = mid.partition(":")
    created = m.get("created") or 0
    # llama-swap reports the declared `capabilities.in`; models declaring none are OCR models
    vision = "image" in (m.get("architecture") or {}).get("input_modalities", ["image"])
    capabilities = ["completion", "vision"] if vision else ["completion"]
    # ocr_hub capability `comparison` (llama-swap `metadata`): models only meant for compare.py
    if "comparison" in ((m.get("meta") or {}).get("llamaswap") or {}).get("capabilities", []):
        capabilities = ["comparison"]
    return {
        "name": mid,
        "model": mid,
        "modified_at": datetime.fromtimestamp(created, timezone.utc).isoformat(),
        "size": 0,
        "digest": hashlib.sha256(mid.encode()).hexdigest(),
        "capabilities": capabilities,
        "details": {
            "parent_model": "",
            "format": "ocrserve",
            "family": family,
            "families": [family],
            "parameter_size": tag.upper() if re.fullmatch(r"\d+(?:\.\d+)?[mb]", tag) else "",
            "quantization_level": "",
        },
    }


class Handler(BaseHTTPRequestHandler):
    upstream = "http://127.0.0.1:8080"

    def _send(self, code: int, body: bytes, ctype: str = "application/json", headers=()) -> None:
        self.send_response(code)
        for k, v in headers:
            if k.lower() not in HOP_BY_HOP and k.lower() not in ("content-type", "content-length"):
                self.send_header(k, v)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        try:
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # The caller timed out or cancelled while the model was running.
            self.close_connection = True

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj).encode())

    def _forward(self) -> None:
        timeout = self.headers.get("X-OCR-Hub-Timeout")
        if timeout is not None:
            del self.headers["X-OCR-Hub-Timeout"]
            if not timeout.isdecimal() or len(timeout) > 9 or int(timeout) < 1:
                return self._json(400, {"error": "X-OCR-Hub-Timeout must be a positive number of seconds"})
            timeout = int(timeout)
        n = int(self.headers.get("Content-Length") or 0)
        data = self.rfile.read(n) if n else None
        req = urllib.request.Request(self.upstream + self.path, data=data, method=self.command,
                                     headers={k: v for k, v in self.headers.items() if k.lower() not in HOP_BY_HOP})
        try:
            try:
                response = urllib.request.urlopen(req, timeout=timeout)
            except urllib.error.HTTPError as e:
                response = e   # forward the upstream status and body, including 502
            with response as r:
                self._send(r.status, r.read(), r.headers.get("Content-Type", "application/json"), r.headers.items())
        except TimeoutError:
            self._json(504, {"error": "llama-swap request timed out"})
        except urllib.error.URLError as e:
            if isinstance(e.reason, TimeoutError):
                return self._json(504, {"error": "llama-swap request timed out"})
            self._json(502, {"error": f"llama-swap unreachable at {self.upstream}: {e.reason}"})
        except ConnectionError as e:
            self._json(502, {"error": f"llama-swap connection failed: {e}"})

    def _route(self) -> None:
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path == "/" and self.command in ("GET", "HEAD"):
            return self._send(200, b"Ollama is running", "text/plain")
        if path == "/api/version" and self.command == "GET":
            return self._json(200, {"version": VERSION})
        if path == "/api/tags" and self.command == "GET":
            auth = {k: v for k, v in self.headers.items() if k.lower() in ("authorization", "x-api-key")}
            try:
                req = urllib.request.Request(self.upstream + "/v1/models", headers=auth)
                with urllib.request.urlopen(req, timeout=30) as r:
                    data = json.load(r).get("data", [])
            except (urllib.error.URLError, ValueError) as e:
                return self._json(502, {"error": f"cannot list models from {self.upstream}: {e}"})
            return self._json(200, {"models": [to_ollama(m) for m in data]})
        return self._forward()

    do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = _route


def main() -> None:
    p = argparse.ArgumentParser("ollama_api")
    p.add_argument("--listen", default="127.0.0.1:11435", help="host:port (Ollama itself uses 11434)")
    p.add_argument("--upstream", default="http://127.0.0.1:8080", help="llama-swap base URL")
    a = p.parse_args()
    host, _, port = a.listen.rpartition(":")
    Handler.upstream = a.upstream.rstrip("/")
    print(f"Ollama-style API on http://{a.listen} -> {Handler.upstream}")
    ThreadingHTTPServer((host or "127.0.0.1", int(port)), Handler).serve_forever()


if __name__ == "__main__":
    main()
