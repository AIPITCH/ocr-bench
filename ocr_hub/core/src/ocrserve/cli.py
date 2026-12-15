"""ocrserve --backend backend:IndraBackend --app-dir models/indra-ocr --port 5800 --opt threads=4"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import sys


def _parse_opt(s: str) -> tuple[str, object]:
    key, sep, raw = s.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"--opt expects KEY=VALUE, got {s!r}")
    try:
        val = json.loads(raw)  # numbers, true/false, null, lists, objects
    except json.JSONDecodeError:
        val = raw  # plain string
    return key.strip(), val


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser("ocrserve")
    p.add_argument("--backend", required=True, help="module:Class, e.g. backend:IndraBackend")
    p.add_argument("--app-dir", default=".", help="directory added to sys.path to import the backend module")
    p.add_argument("--model-id", default=None, help="id reported by /v1/models (use llama-swap's ${MODEL_ID})")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    p.add_argument("--max-concurrency", type=int, help="parallel requests (default: one per GPU worker)")
    p.add_argument("--opt", action="append", type=_parse_opt, default=[], help="backend option KEY=VALUE (repeatable)")
    p.add_argument("--log-level", default="info")
    a = p.parse_args(argv)

    logging.basicConfig(level=a.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    sys.path.insert(0, os.path.abspath(a.app_dir))
    mod_name, _, cls_name = a.backend.partition(":")
    cls = getattr(importlib.import_module(mod_name), cls_name)
    backend = cls(**dict(a.opt))

    from .gpu import gpu_backend
    from .server import create_app
    import uvicorn

    backend = gpu_backend(backend)
    app = create_app(backend, a.model_id or backend.name, a.max_concurrency or len(getattr(backend, "devices", [0])))
    uvicorn.run(app, host=a.host, port=a.port, log_level=a.log_level)


if __name__ == "__main__":
    main()
