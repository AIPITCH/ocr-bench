"""Loading of ocr-bench run reports (``run_results/<ts>_run_results.json``).

A run report, as written by ``run.py``::

    {
      "files":   [{"filename", "filepath", "filehash"}],
      "models":  [{"name", "model", ..., "run_time_spent", "load_time_spent"}],
      "prompts": [{"name", "prompt", ["format"]}],
      "results": [{"model", "vram_usage", "file", "prompt", "iteration", "status",
                   "start_time", "image_time_spent", "model_response",
                   ["error_message"], ["ocr_hub_response"]}]
    }
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RunResult:
    run_id: str
    model: str
    file: str
    prompt: str | None
    iteration: int
    status: str
    response: Any
    image_time_spent: float | None = None
    error_message: str | None = None
    vram_usage: int | None = None
    task_id: str | None = None


@dataclass
class RunReport:
    path: Path
    run_id: str
    sha256: str
    files: dict[str, dict]            # filename -> {"filename", "filepath", "filehash"}
    models: dict[str, dict]           # model name -> model info
    prompts: dict[str, dict]          # prompt name -> {"name", "prompt", ...}
    results: list[RunResult] = field(default_factory=list)
    gpus: list[dict] = field(default_factory=list)
    dry_run: bool = False


def prompt_sha256(prompt_text: str | None) -> str:
    return hashlib.sha256((prompt_text or "").encode("utf-8")).hexdigest()


def load_report(path: str | Path, legacy_prompt: str | None = None) -> RunReport:
    path = Path(path)
    raw = path.read_bytes()
    data = json.loads(raw)
    for key in ("files", "models", "results"):
        if key not in data:
            raise ValueError("{} is not an ocr-bench run report (missing '{}')".format(path, key))
    m = re.search(r"^(\d+)_run_results\.json$", path.name)
    run_id = m.group(1) if m else path.stem

    prompts = {p["name"]: p for p in data.get("prompts") or [] if isinstance(p, dict) and "name" in p}
    results = []
    for r in data["results"]:
        prompt = r.get("prompt", legacy_prompt)   # reports older than prompts.yml have no prompt
        results.append(RunResult(
            run_id=run_id,
            model=r["model"],
            file=r["file"],
            prompt=prompt,
            iteration=int(r.get("iteration", 1) or 1),
            status=r.get("status", "ok"),
            response=r.get("model_response"),
            image_time_spent=r.get("image_time_spent"),
            error_message=r.get("error_message"),
            vram_usage=r.get("vram_usage"),
            task_id=r.get("task_id"),
        ))
    return RunReport(
        path=path,
        run_id=run_id,
        sha256=hashlib.sha256(raw).hexdigest(),
        files={f["filename"]: f for f in data["files"]},
        models={(m.get("model") or m.get("name")): m for m in data["models"]},
        prompts=prompts,
        results=results,
        gpus=data.get("gpus") or [],
        dry_run=data.get("dry_run", False),
    )
