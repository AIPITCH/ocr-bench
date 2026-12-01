# OCR hub: many Hugging Face OCR/STR models behind one Ollama-style endpoint

```
client (OpenAI SDK, curl, Open WebUI...)
   │  POST /v1/chat/completions  {"model": "teleocr", messages: [image/PDF parts]}
   ▼
llama-swap :8080 ── starts / stops model processes on demand, routes on "model"
   ├─ indra-ocr      models/indra-ocr/.venv   (onnxruntime, CPU)
   ├─ trocr-*        models/trocr/.venv       (torch + transformers 4.x)
   └─ teleocr[-vllm] models/teleocr/.venv     (torch 2.8, transformers 4.57, vllm 0.11)
```

Each model folder is an independent **uv project** with its own `.venv` and its own pins.
They only share `core/` (`ocrserve`), a tiny FastAPI shell with deliberately loose
dependencies, installed editable into each env. So library conflicts between models
can't happen.

## Layout

```
core/                     ocrserve: OpenAI-compatible server + Backend base class
  src/ocrserve/backend.py   Backend / InputDoc / Page / OCRResult  (the contract)
  src/ocrserve/inputs.py    image_url / file parts -> bytes (data:, https:, file:)
  src/ocrserve/server.py    /health /v1/models /v1/chat/completions /v1/ocr
  src/ocrserve/cli.py       `ocrserve --backend module:Class --opt k=v ...`
models/
  indra-ocr/   pyproject.toml + backend.py   (datalab-to/indra-ocr)
  teleocr/     pyproject.toml + backend.py   (XingChen-AGI/TeleOCR)
  trocr/       pyproject.toml + backend.py   (any VisionEncoderDecoder STR model)
  _template/   copy me to add a model
llama-swap/
  config.yaml               models, groups, TTLs, aliases
  models.d/                 one extra YAML per added model (-config-dir)
scripts/
  setup.sh                  uv sync every model env
  client_example.py         OpenAI SDK client
  ollama_api.py             Ollama-style /api/tags + /api/version in front of llama-swap
  start.sh                  start llama-swap + ollama_api.py together
```

## Setup

```bash
# 1. tools
curl -LsSf https://astral.sh/uv/install.sh | sh
# llama-swap: binary from https://github.com/mostlygeek/llama-swap/releases (or brew / docker)

# 2. environments (one .venv per model folder)
./scripts/setup.sh                 # all
./scripts/setup.sh indra-ocr       # just one

# 3. run
export OCR_HUB=$PWD
llama-swap -config llama-swap/config.yaml -config-dir llama-swap/models.d \
           -listen 127.0.0.1:8080 -watch-config
```

Optional, for Ollama-style clients (e.g. ocr-bench) that list models with `/api/tags`:

```bash
python3 scripts/ollama_api.py --listen 127.0.0.1:11435 --upstream http://127.0.0.1:8080
curl localhost:11435/api/tags      # Ollama format
```

Or start both at once (Ctrl-C stops both; override `SWAP_LISTEN`, `OLLAMA_LISTEN`, `LLAMA_SWAP`):

```bash
./scripts/start.sh
```

It is stdlib only (no venv). `/`, `/api/version` and `/api/tags` are answered the
Ollama way; every other path (`/v1/...`, `/upstream/...`, `/running`, `/unload`) is
forwarded unchanged to llama-swap, so clients need only this one URL.

The TeleOCR env needs Linux + an NVIDIA GPU (TeleOCR pins torch 2.8 / vllm 0.11 and
Python < 3.13). Indra OCR and TrOCR run on CPU.

## Use

```bash
curl localhost:8080/v1/models
python scripts/client_example.py indra-ocr scan.png
python scripts/client_example.py teleocr report.pdf
python scripts/client_example.py teleocr:photo phone_picture.jpg
python scripts/client_example.py teleocr:table table_crop.png
python scripts/client_example.py trocr-printed word1.png word2.png
```

Request format = standard OpenAI chat:

```python
client.chat.completions.create(
    model="indra-ocr",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
        {"type": "file", "file": {"filename": "a.pdf", "file_data": "data:application/pdf;base64,..."}},
    ]}],
    extra_body={"ocr_options": {"format": "json"}},    # optional, backend-specific
)
```

- `choices[0].message.content` holds the text/markdown (pages joined with `---`).
- `resp.model_extra["ocr"]["pages"]` holds per-page structured data (boxes, blocks, timings).
- `stream: true` is supported (one chunk), so chat UIs like Open WebUI work.
- Native multipart: `curl localhost:8080/upstream/indra-ocr/v1/ocr -F files=@a.pdf -F 'options={"format":"json"}'`.
- Text parts are passed to the backend as `prompt` (used by prompt-driven VLM backends).

### Aliases (same process, different defaults, no reload)

| id | effect |
|---|---|
| `indra-ocr:json` | lines + boxes + layout blocks |
| `indra-ocr:math` | LaTeX for math lines |
| `teleocr:photo` | Segmentation layout (camera, curved pages) |
| `teleocr:table` / `:formula` / `:line` | skip layout; whole image is one table / formula / text line |

Made with llama-swap `filters.setParamsByID`, which replaces the request's `ocr_options`.

### Options

| model | CLI `--opt` (load time) | per-request `ocr_options` |
|---|---|---|
| indra-ocr | `threads`, `model_dir`, defaults for request keys | `format` md/text/json, `mode` auto/ocr/text, `math`, `furniture`, `image_ocr`, `dpi`, `max_pages`, `password` |
| teleocr | `model_id`, `engine` transformers/vllm, `device`, `dtype`, `attn`, `gpu_memory_utilization`, `max_model_len` | `layout_mode` Detection/Segmentation/Region, `task` text/table/equation/code/seal/char, `drop_paratext`, `format` md/json, `max_new_tokens`, `dpi` |
| trocr | `model_id`, `device`, `dtype` | `num_beams`, `max_new_tokens` |

## Adding a model from the Hub

1. `cp -r models/_template models/<name>`
2. In `pyproject.toml`, pin exactly what the model card needs (transformers, torch, timm,
   custom package...). If it needs a specific torch/CUDA build, add a `[[tool.uv.index]]`
   like `models/trocr/pyproject.toml` does.
3. In `backend.py`, implement `load()` (weights) and `ocr()` (images in, `Page`s out).
   PDFs are rasterized for you unless `accepts_pdf = True`.
4. `./scripts/setup.sh <name>`, then test it alone:
   `cd models/<name> && .venv/bin/ocrserve --backend backend:MyBackend --port 5900`
5. Add an entry in `llama-swap/models.d/<name>.yaml` (see `examples.yaml.disabled`) and
   put its id in the `cpu` or `gpu` group in `config.yaml`.
   With `-watch-config`, llama-swap picks it up without a restart.

Several checkpoints of the same family can share one env: just add more llama-swap
entries with a different `--opt model_id=...` (see `trocr-printed` / `trocr-str`).

If vLLM (or SGLang, llama.cpp) already supports a chat-style OCR VLM, you don't need
a backend. Point a llama-swap entry at `vllm serve` from its own env (example in
`models.d/examples.yaml.disabled`).

## Notes

- Model loading happens in a background thread. `/health` returns 503 until the
  weights are ready, and llama-swap queues requests meanwhile. If loading fails, the
  process exits so llama-swap reports the error right away
  (`OCRSERVE_KEEP_ALIVE_ON_ERROR=1` keeps it alive for debugging).
- Inference is serialized per process (`--max-concurrency 1`) because most HF models
  aren't thread-safe. For throughput, use the vLLM engine or run more entries.
- Security: remote URLs are fetched (`OCRSERVE_ALLOW_REMOTE_URLS=0` disables that), and
  local `file://` paths are off unless `OCRSERVE_ALLOW_LOCAL_FILES=1`. Model servers bind
  to 127.0.0.1. Set `apiKeys:` in config.yaml before exposing port 8080.
- Groups: the `cpu` group is persistent (never evicted). The `gpu` group swaps
  (one GPU model at a time) without touching CPU models.
