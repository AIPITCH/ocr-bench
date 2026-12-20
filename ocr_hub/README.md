# OCR hub: many Hugging Face OCR/STR models behind one Ollama-style endpoint

```
client (OpenAI SDK, curl, Open WebUI...)
   │  POST /v1/chat/completions  {"model": "teleocr:1.2b", messages: [image/PDF parts]}
   ▼
llama-swap :8080 ── starts / stops model processes on demand, routes on "model"
   ├─ indra-ocr:1.25m        models/indra-ocr/.venv
   ├─ trocr-printed:61.4m    models/trocr/.venv
   ├─ easyocr:24.6m          models/easyocr/.venv
   ├─ teleocr:1.2b           models/teleocr/.venv
   ├─ molmo3:8b              models/molmo3-8b/.venv
   ├─ unlimited-ocr:3.3b     models/unlimited-ocr/.venv
   ├─ unlimited-ocr-2:3.3b   models/unlimited-ocr-2/.venv
   ├─ embeddinggemma2:740m   models/embeddinggemma2/.venv  (/v1/embeddings)
   ├─ bertscore:561m         models/bertscore/.venv        (/v1/compare)
   ├─ spice:lg               models/spice/.venv            (/v1/compare)
   └─ hy-mt3:30b             llama.cpp (translation, GGUF)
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
  src/ocrserve/server.py    /health /v1/models /v1/chat/completions /v1/ocr /v1/embeddings /v1/compare
  src/ocrserve/cli.py       `ocrserve --backend module:Class --opt k=v ...`
models/
  indra-ocr/   pyproject.toml + backend.py   (datalab-to/indra-ocr)
  teleocr/     pyproject.toml + backend.py   (XingChen-AGI/TeleOCR)
  molmo3-8b/   pyproject.toml + backend.py   (allenai/Molmo3-8B)
  unlimited-ocr/   shared backend + Transformers 4.57.1 environment
  unlimited-ocr-2/ Transformers 4.52.1 environment for the second checkpoint
  trocr/       pyproject.toml + backend.py   (any VisionEncoderDecoder STR model)
  easyocr/     pyproject.toml + backend.py   (JaidedAI/EasyOCR, detection + recognition)
  embeddinggemma2/  pyproject.toml + backend.py   (google/embeddinggemma-2, text embeddings)
  bertscore/   pyproject.toml + backend.py   (BERTScore, text comparison)
  spice/       pyproject.toml + backend.py   (SPICE, text comparison)
  _template/   copy me to add a model
llama-swap/
  config.yaml               models, groups, TTLs, aliases
  models.d/                 one extra YAML per added model (-config-dir)
    embeddinggemma2.yaml      EmbeddingGemma 2 embeddings (used by ../compare.py)
    bertscore.yaml            BERTScore text comparison (only for ../compare.py)
    spice.yaml                SPICE text comparison (only for ../compare.py)
    hy-mt3.yaml               Hy-MT3 translation, served by llama.cpp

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
# llama.cpp (only for hy-mt3):  curl -LsSf https://llama.app/install.sh | sh

# 2. environments (one .venv per model folder)
./setup.sh                 # all

# 3. run
export OCR_HUB=$PWD
llama-swap -config llama-swap/config.yaml -config-dir llama-swap/models.d \
           -listen 127.0.0.1:8080 -watch-config
```

Optional, for Ollama-style clients (e.g. ocr-bench) that list models with `/api/tags`:

```bash
python3 ollama_api.py --listen 127.0.0.1:11435 --upstream http://127.0.0.1:8080
curl localhost:11435/api/tags      # Ollama format
```

Or start both at once (Ctrl-C stops both; override `SWAP_LISTEN`, `OLLAMA_LISTEN`, `LLAMA_SWAP`):

```bash
./start.sh
```

It is stdlib only (no venv). `/`, `/api/version` and `/api/tags` are answered the
Ollama way (each model with its `capabilities`: `vision` unless declared text-only, only
`comparison` for comparison models, see `bertscore` and `spice` below); every other path (`/v1/...`, `/upstream/...`, `/running`, `/unload`) is
forwarded unchanged to llama-swap, so clients need only this one URL.

The TeleOCR env needs Linux + an NVIDIA GPU (TeleOCR pins torch 2.8 / vllm 0.11 and
Python < 3.13). Indra OCR uses its CPU ONNX pipeline.

## Multiple GPUs

For replicated backends with two or more visible CUDA devices, `ocrserve` starts a separate copy of
the active model on each device. Each process sees only its assigned GPU.
This increases throughput for independent work, not the memory available
to a single model. A single image is not split across GPUs. If a copy
cannot load, the hub logs the failure and uses the remaining workers.
With one GPU or none, the original single-process backend is used.

- **Molmo3-8B:** one worker with automatic placement across visible GPUs by
  default. See [Molmo3 startup](#ai2-molmo3-8b) for replication and diagnostics.
- **EasyOCR, TrOCR, TeleOCR and both Unlimited-OCR versions:** requests and
  documents (including rasterized PDF pages) go to available workers. TrOCR
  and EasyOCR now use the default PyTorch wheels and retain CPU fallback.
  After upgrading, run `uv sync --project models/easyocr` and
  `uv sync --project models/trocr` from this directory and restart the hub.
- **EmbeddingGemma 2 and BERTScore:** batches are split across workers and
  returned in input order. BERTScore IDF uses the full reference set. Set
  `embeddinggemma2_facts.batch_size` or `embeddinggemma2.batch_size` in
  `../compare_metrics.yml` at least as high as the GPU count to feed all workers.
- **SPICE:** the default is CPU. For GPU dependency parsing, after setup run
  `uv sync --project models/spice --extra cuda12` or use `--extra cuda13`
  for the matching CUDA installation, then restart. The parser uses
  [spaCy GPU support](https://spacy.io/usage); WordNet and tuple scoring stay on CPU.
- **Indra OCR:** the bundled CPU-only backend is unchanged.

To select GPUs, start the hub with e.g. `CUDA_VISIBLE_DEVICES=0,2 ./start.sh`.
Use a single ID to load only one copy. Explicit device choices such as
`--opt device=cpu` (where supported) and EasyOCR's `--opt gpu=false` disable
replication. The backend's `/health` response reports the request capacity
as `workers`. See [run.py concurrency](../EVAL.md#parallel-requests).

## Ai2 Molmo3-8B

For an existing installation, stop the hub, then from `ocr_hub/` run:

```bash
uv sync --no-active --project models/molmo3-8b
./start.sh
```

New installations include this environment via `./setup.sh`. The route also
runs `uv sync` if the model's `.venv/bin/ocrserve` is missing. From another
terminal in `ocr_hub/`, try `python client_example.py molmo3:8b scan.png`
or select `molmo3:8b@ocr_hub` in `../run.py -t image`.

The [Ai2 model card](https://huggingface.co/allenai/Molmo3-8B) recommends
24 GB of GPU memory and about 35 GB of disk for the checkpoint. The first
request downloads the weights. To pre-download, run
`models/molmo3-8b/.venv/bin/hf download allenai/Molmo3-8B` before starting
the hub. llama-swap allows up to 3600 seconds for startup (global
`healthCheckTimeout` in `llama-swap/config.yaml`; llama-swap ignores
per-model values, so a lower global value stops the download). For a local
checkpoint use `MOLMO3_MODEL_ID=/absolute/path/to/checkpoint ./start.sh`.

By default one process loads one whole copy on the visible GPU with the
most free memory (at least 20 GB, change with `--opt min_free_gb=N`).
If no GPU has enough, layers are split across GPUs with Transformers
`device_map="auto"` and Hugging Face Hub kernels (Liger/Triton) are disabled,
as they may fail across devices. `--opt device=split` forces the split and
`--opt device=cuda:N` selects a GPU. The backend uses bfloat16 on supported
GPUs, otherwise float16 on CUDA or float32 on CPU. Only if each GPU can hold
an entire copy, append `--opt device=cuda` to the route command to replicate.

If loading fails, stop the hub and run the launcher directly from `ocr_hub/`
to see the device selection and complete error in the terminal:

```bash
bash models/molmo3-8b/start.sh --model-id molmo3:8b --port 5900
# In another terminal, wait for status "ok":
curl http://127.0.0.1:5900/health
```

If inference fails, `run.py` stores the server's error in `error_message`
(e.g. `OCR hub HTTP 500: {"detail": ...}`). The full traceback follows
`inference failed:` in the llama-swap log (`curl http://127.0.0.1:8080/logs`)
or in the terminal of the direct launcher command above.

If the log reports CUDA unavailable on an NVIDIA machine, check the driver
and PyTorch build. For systems requiring CUDA 12.8 wheels, stop the hub and
run `uv sync --no-active --project models/molmo3-8b --index https://download.pytorch.org/whl/cu128`.
Restart the hub after changing the environment.

Each image or PDF page is processed independently. With no prompt the model
is asked to transcribe visible text in reading order. Explicit prompts pass
through unchanged. The backend returns generated text, not video, masks or
the model's separate spatial grounding outputs. Generation is greedy and
defaults to 4096 new tokens per page; PDF rendering defaults to 200 DPI.

## Baidu Unlimited-OCR

From `ocr_hub/`, run `./setup.sh` then `./start.sh`. The routes in
`llama-swap/models.d/unlimited-ocr.yaml` start the same backend in two
separate environments. Both use CUDA with bfloat16 and load Hugging Face
custom code (`trust_remote_code=True`). See the model cards for
[Unlimited-OCR](https://huggingface.co/baidu/Unlimited-OCR) and
[Unlimited-OCR-2](https://huggingface.co/baidu/Unlimited-OCR-2).

```bash
python client_example.py unlimited-ocr:3.3b scan.png
python client_example.py unlimited-ocr-2:3.3b report.pdf
```

In `../run.py -t image`, select `unlimited-ocr:3.3b@ocr_hub` or
`unlimited-ocr-2:3.3b@ocr_hub`. **Image only (no prompt)** sends no instructions:
the backend supplies only the required image markers. For a prompted run,
use e.g. `document parsing.` for v1 or `Multi page parsing.` for v2.
PDFs are rasterized and processed one page at a time (default 200 dpi).

Both versions default to 4096 new tokens per page. Unlimited-OCR-2 uses
the page-count guard only for `Multi page parsing.`. For custom prompts
and image-only requests it can stop without generating a page marker.

The bundled base configuration lists Indra, EasyOCR, TrOCR and TeleOCR.
If you already have a custom hub, keep its configuration and add the new
YAML fragment to its models directory. Include both IDs in your GPU group
if you use explicit groups. Other optional routes shown here require your
own configuration.

## Use

```bash
curl localhost:8080/v1/models
python client_example.py indra-ocr:1.25m scan.png
python client_example.py teleocr:1.2b report.pdf
python client_example.py teleocr:1.2b phone_picture.jpg
python client_example.py teleocr:1.2b table_crop.png
python client_example.py trocr-printed:61.4m word1.png word2.png
python client_example.py easyocr:24.6m street_sign.jpg
```

Request format = standard OpenAI chat:

```python
client.chat.completions.create(
    model="indra-ocr:1.25m",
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
- Native multipart: `curl localhost:8080/upstream/indra-ocr:1.25m/v1/ocr -F files=@a.pdf -F 'options={"format":"json"}'`.
- Text parts are passed to the backend as `prompt` (used by prompt-driven VLM backends).

### Model IDs and sizes

Use `model:size` in API requests. Only the benchmark appends `@ocr_hub`.
Restart the hub after upgrading. Existing environment paths are unchanged;
the previous route IDs remain aliases and are not listed twice. Use
`ocr_options` for output formats and task modes, not a second tag.

Tags use nominal or rounded default checkpoint sizes, not memory requirements.
See [Indra](https://huggingface.co/datalab-to/indra-ocr),
[TrOCR](https://huggingface.co/microsoft/trocr-small-printed),
[TeleOCR](https://huggingface.co/XingChen-AGI/TeleOCR),
[Unlimited-OCR](https://huggingface.co/api/models/baidu/Unlimited-OCR),
[Unlimited-OCR-2](https://huggingface.co/api/models/baidu/Unlimited-OCR-2)
and [XLM-R large](https://huggingface.co/api/models/FacebookAI/xlm-roberta-large).
EasyOCR counts the default CRAFT detector and English generation-2 recognizer
together (about 24.6M); other languages may differ. EmbeddingGemma uses the
full checkpoint size. SPICE uses the size label of its spaCy pipeline
(`en_core_web_lg`), not a parameter count.

### Options

| model | CLI `--opt` (load time) | per-request `ocr_options` |
|---|---|---|
| indra-ocr | `threads`, `model_dir`, defaults for request keys | `format` md/text/json, `mode` auto/ocr/text, `math`, `furniture`, `image_ocr`, `dpi`, `max_pages`, `password` |
| teleocr | `model_id`, `engine` transformers/vllm, `device`, `dtype`, `attn`, `gpu_memory_utilization`, `max_model_len` | `layout_mode` Detection/Segmentation/Region, `task` text/table/equation/code/seal/char, `drop_paratext`, `format` md/json, `max_new_tokens`, `dpi` |
| trocr | `model_id`, `device`, `dtype` | `num_beams`, `max_new_tokens` |
| unlimited-ocr / unlimited-ocr-2 | `model_id`, `version` | `max_new_tokens`, `dpi` |
| molmo3-8b | `model_id` (checkpoint or local path), `device` (auto/cuda/cpu) | `max_new_tokens`, `dpi` |
| easyocr | `gpu` auto/true/false, `model_dir`, defaults for request keys | `langs` (e.g. `fr,de,en`), `format` text/json, `paragraph`, `decoder` greedy/beamsearch/wordbeamsearch, `beam_width`, `min_conf`, `dpi` |

Set a positive generation limit with `--opt max_new_tokens=1024` or
`ocr_options.max_new_tokens`. Chat requests also accept `max_completion_tokens`
or `max_tokens`; an explicit OCR option takes precedence. TrOCR defaults to
64 new tokens per image and TeleOCR to 2048 per layout pass and per region.
These limits can truncate output and do not replace the request timeout.

`easyocr` ([JaidedAI/EasyOCR](https://github.com/JaidedAI/EasyOCR), Apache 2.0) detects
words with CRAFT and reads them with a CRNN per language group (80+ languages); its
weights are downloaded to `~/.EasyOCR/model` (`--opt model_dir=...`): the detector and the
recognizer of the default `langs` on the first start, the recognizer of another script
on its first request. The backend groups the detected boxes into text lines (top to
bottom, left to right).

`langs` is a comma separated list of [EasyOCR language codes](https://www.jaided.ai/easyocr/)
(default `en`, set with `--opt langs=...` or per request). All the languages of a list
must share one recognizer (Latin, Cyrillic, Arabic, Devanagari...; most also accept `en`;
some, like `ja`, `ko`, `th` or `ch_sim`, only with `en`); an unknown or incompatible list
gives HTTP 400. One reader is kept per list (up to 4), so several lists share the process.
For a fixed language list set `--opt langs=fr,en` in `llama-swap/config.yaml`. GPU detection
is automatic; use `--opt gpu=false` to force CPU.

## Text modules (not OCR)

The three comparison modules are loaded on demand.

### `embeddinggemma2:740m`: text embeddings

[EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) in its own env, on the
OpenAI `/v1/embeddings` route. ocr-bench's `compare.py` uses it for its `embeddinggemma2`
and `embeddinggemma2_facts` metrics (see ../COMPARE.md). It is `unlisted`: callable by id, but hidden from `/v1/models`
and `/api/tags`, so only `compare.py` sees it and `run.py` does not offer it.

```bash
curl localhost:8080/v1/embeddings -H 'Content-Type: application/json' -d '{
  "model": "embeddinggemma2:740m", "input": ["Rue de la Gare", "Rue de la gare"],
  "dimensions": 256, "ocr_options": {"prompt_name": "STS"}}'
```

`data[i].embedding` are L2-normalised vectors; `embedding_info` reports the model, device,
dtype, task prompt and the number of truncated texts.

| CLI `--opt` (load time) | per-request `ocr_options` |
|---|---|
| `model_id`, `revision`, `device`, `dtype`, `max_seq_length` | `prompt_name` (default `STS`, `null` = none), `batch_size`, `truncate_dim` (= OpenAI `dimensions`) |

### `bertscore:561m`: text comparison

[BERTScore](https://github.com/Tiiiger/bert_score) (greedy matching of contextual token
embeddings: precision, recall, F1) in its own env, on the non-OpenAI `/v1/compare` route,
reached through llama-swap at `/upstream/bertscore:561m/v1/compare`. ocr-bench's `compare.py`
uses it for its `bertscore` metric (see ../COMPARE.md).

It has the ocr_hub `comparison` capability, besides the `image` and `text` input types:
llama-swap's `capabilities.in` only accepts `text`, `audio`, `image` and `video`, so it is
declared in the entry's `metadata` (`metadata: { capabilities: [comparison] }`), which
llama-swap passes through in `/v1/models` (`meta.llamaswap.capabilities`). `ollama_api.py`
then reports it in `/api/tags` with `capabilities: ["comparison"]` only, and `run.py` skips
such models: only `compare.py` uses it.

```bash
curl localhost:8080/upstream/bertscore:561m/v1/compare -H 'Content-Type: application/json' -d '{
  "candidates": ["Rue de la Gare"], "references": ["Rue de la gare"],
  "ocr_options": {"idf": false}}'
```

`data[i]` holds `f1`, `precision` and `recall` of pair `i`; `comparison_info` reports the
model, layer, max length, device, baseline and the number of truncated texts.

| CLI `--opt` (load time) | per-request `ocr_options` |
|---|---|
| `model_type` (default `xlm-roberta-large`), `num_layers`, `max_length`, `device`, `dtype` | `idf`, `rescale_with_baseline`, `lang`, `baseline_path`, `long_text` (`window`/`truncate`), `window_overlap`, `batch_size`, `candidate_chunk` |

### `spice:lg`: text comparison

[SPICE](https://github.com/peteanderson80/SPICE) (Semantic Propositional Image Caption
Evaluation: both texts parsed into scene-graph tuples, objects / attributes / relations,
matched by lemma or WordNet synonym: precision, recall, F1) in its own env, on
`/v1/compare` like `bertscore`, with the same `comparison` capability. ocr-bench's
`compare.py` uses it for its `spice` metric (see ../COMPARE.md).

`backend.py` is a Python port of the Java original (AGPL-3.0): same tuple patterns,
scene-graph merging, tuple matching, F-score and tuple subsets, but spaCy instead of
Stanford CoreNLP 3.6.0 for the dependency parse and NLTK's WordNet 3.0 instead of
Meteor 1.5's for the synonyms, so scores are close to (Pearson 0.95 on SPICE's test set),
not identical to, the Java ones. It runs on CPU unless GPU parsing is enabled. The spaCy model
(`en_core_web_lg`) is a dependency in `pyproject.toml`; WordNet is downloaded into the
venv on the first start.

```bash
curl localhost:8080/upstream/spice:lg/v1/compare -H 'Content-Type: application/json' -d '{
  "candidates": ["Two dogs play with a red ball."], "references": ["Two puppies are playing with a ball."],
  "ocr_options": {"synsets": true, "subset": "all"}}'
```

`data[i]` holds `f1`, `precision` and `recall` of pair `i`; `comparison_info` reports the
spaCy and WordNet versions, the options and the number of tuples.

| CLI `--opt` (load time) | per-request `ocr_options` |
|---|---|
| `spacy_model` (default `en_core_web_lg`, must be installed in the venv) | `synsets` (default `true`; `false` = exact lemmas, SPICE `-noSynsets`), `subset` (`all`, `object`, `attribute`, `relation`, `color`, `count`, `size`; SPICE `-subset`) |

### `hy-mt3:30b`: translation

[Hy-MT3 30B-A3B GGUF](https://huggingface.co/tencent/Hy-MT3-30B-A3B-GGUF) (102 languages,
tolerant to OCR errors) served directly by llama.cpp: no venv, no backend, only
`llama-swap/models.d/hy-mt3.yaml`. It needs the `llama` binary on `PATH` (or set the
`llama_serve` macro of that file to `llama-server` or to an absolute path). The first
start downloads the weights (`Q4_K_M`, 19.5 GB; macro `quant` selects another one). The
entry sets the model card's sampling parameters and 8192-token context.

It is listed like the OCR models, so `run.py` offers it as `hy-mt3:30b@ocr_hub`. Its entry
declares text-only input (`capabilities.in`), which `ollama_api.py` reports in `/api/tags`
(no `vision` capability); `run.py` then offers it only for text input and sends it the
prompt followed by the content of the selected text file.

It is a plain text chat model; the prompt follows the model card (no system prompt, full
language name):

```bash
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "hy-mt3:30b", "messages": [{"role": "user", "content":
  "Translate the following text into English. Note that you should only output the translated result without any additional explanation:\n\nRue de la Gare"}]}'
```

## Adding a model from the Hub

1. `cp -r models/_template models/<name>`
2. In `pyproject.toml`, pin exactly what the model card needs (transformers, torch, timm,
   custom package...). If it needs a specific torch/CUDA build, add a `[[tool.uv.index]]`
   for the appropriate wheels.
3. In `backend.py`, implement `load()` (weights) and `ocr()` (images in, `Page`s out).
   PDFs are rasterized for you unless `accepts_pdf = True`.
   (An embedding model implements `embed()` instead, see `models/embeddinggemma2`; a
   comparison model implements `compare()`, see `models/bertscore` or `models/spice`.)
4. `./setup.sh <name>`, then test it alone:
   `cd models/<name> && .venv/bin/ocrserve --backend backend:MyBackend --port 5900`
5. Add an entry in `llama-swap/models.d/<name>.yaml` (see `examples.yaml.disabled`) and
   put its id in the `cpu` or `gpu` group in `config.yaml`.
   With `-watch-config`, llama-swap picks it up without a restart.

Several checkpoints of the same family can share one env: just add more llama-swap
entries with a different `--opt model_id=...` (see `trocr-printed` / `trocr-str`).

If vLLM (or SGLang, llama.cpp) already supports a chat-style OCR VLM, you don't need
a backend. Point a llama-swap entry at `vllm serve` from its own env (example in
`models.d/examples.yaml.disabled`; `models.d/hy-mt3.yaml` does it with llama.cpp).

## Notes

- Model loading happens in a background thread. `/health` returns 503 until the
  weights are ready, and llama-swap queues requests meanwhile. If loading fails, the
  process exits so llama-swap reports the error right away
  (`OCRSERVE_KEEP_ALIVE_ON_ERROR=1` keeps it alive for debugging).
- Inference is serialized per GPU worker. Use `--max-concurrency 1` to
  accept only one request at a time across the backend.
- Security: remote URLs are fetched (`OCRSERVE_ALLOW_REMOTE_URLS=0` disables that), and
  local `file://` paths are off unless `OCRSERVE_ALLOW_LOCAL_FILES=1`. Model servers bind
  to 127.0.0.1. Set `apiKeys:` in config.yaml before exposing port 8080.
- Groups: the `cpu` group is persistent (never evicted). The `gpu` group swaps
  (one GPU model at a time) without touching CPU models.
