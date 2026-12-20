# Evaluation tool

## Two model sources

Models come from both Ollama (`ollama_url`, default `http://localhost:11434`) and
ocr_hub (`ocr_hub_url`, default `http://localhost:11435`, i.e. ocr_hub's
`ollama_api.py`); both URLs are set at the top of `run.py` and both
instances must be reachable.
ocr_hub models show up as `<model>:<size>@ocr_hub` (e.g. `teleocr:1.2b@ocr_hub`,
`easyocr:24.6m@ocr_hub`). The OCR-only ones (`indra-ocr:1.25m`, `trocr-*`, `easyocr:24.6m`) ignore the
prompt and always answer text or markdown (JSON prompts are stored as text). Their
VRAM usage is not reported (`null`).
[`molmo3:8b@ocr_hub`](ocr_hub/README.md#ai2-molmo3-8b) accepts image prompts
and defaults to transcription for the empty prompt.
Text-only ocr_hub models (the `hy-mt3:30b` translation model) are only offered for
text input, the other ocr_hub models (OCR) only for image input. ocr_hub's
`embeddinggemma2:740m` module is not listed, and its `bertscore:561m` and `spice:lg` modules have
the `comparison` capability, which `run.py` skips: all three are only used by `compare.py`.

## Parallel requests

`run.py` still tests one model at a time. For each model it submits independent
file, prompt and iteration combinations concurrently, keeping the original
report order. The model's `workers` field records the request limit, not the
number of GPUs physically used. With parallel requests, individual timings
overlap; compare throughput using the model's total `run_time_spent`.

Each processing line starts with a random 32-bit ID and progress, e.g. `[task 09fa27bc] [50%]`.
Progress counts completed tasks (including errors and timeouts) across all
selected models, iterations, prompts and files after PDF conversion.
The matching JSON result stores `"task_id": "09fa27bc"` as eight lowercase
hex digits, including leading zeros. IDs are unique within a run across all models.
Setup and model summaries have no task ID.

```text
[task 09fa27bc] [0%] Processing page.png with trocr-printed:61.4m@ocr_hub (prompt: empty, iteration: 1/1)
[task a73c4e10] [0%] Processing scan.png with trocr-printed:61.4m@ocr_hub (prompt: empty, iteration: 1/1)
[task 09fa27bc] [50%] Time spent on this image: 0:00:02.000456
[task a73c4e10] [50%] Timeout!
[task a73c4e10] [100%] Time spent on this image: 0:04:00.000123
```

- Hub: use the ready worker count from `/health`, or one for backends
  that do not report it. See [multiple GPUs](ocr_hub/README.md#multiple-gpus).
- Ollama: the client uses the local NVIDIA device count, limited by
  `CUDA_VISIBLE_DEVICES`, or one if NVML is unavailable. Ollama controls
  placement and parallel execution. For example, on a two-GPU server,
  start the Ollama service with `OLLAMA_SCHED_SPREAD=1 OLLAMA_NUM_PARALLEL=2
  ollama serve`. Lower parallelism if memory is tight. See
  [Ollama server settings](https://github.com/ollama/ollama/blob/main/envconfig/config.go).
- Use `./run.py --workers 1` for serial requests or `-w N` to cap concurrency.
  This does not change how many model copies the server loads.

## Inference timeouts

`run.py` limits each Ollama or hub inference request to **240 seconds**
by default. Partial response data does not restart the deadline. Time in
the worker queue and model loading are separate (hub loading: 900 seconds
by default; Molmo3 gets 3600 seconds plus 60 seconds of client margin,
matching the hub's global llama-swap `healthCheckTimeout`).
The hub proxy gets up to one second less to return a timeout within the
client deadline. There is no extra client grace period.

Set `OCR_HUB_TIMEOUT` to a positive integer in seconds to override the hub
limit, e.g. `OCR_HUB_TIMEOUT=600 ./run.py`. Use `unset OCR_HUB_TIMEOUT`
to restore four minutes if you previously exported a longer timeout.

HTTP 504 is recorded as `timeout`; HTTP 502 remains an error. Tasks are
not retried. A timeout closes the proxy's upstream request but may not stop
GPU computation immediately. If a client disconnects early, the proxy
discards the late response. Direct Ollama requests still use 240 seconds.

## Input

`run.py` first asks for the input type, `image` or `text`, like models, files and
prompts (`-t|--input image|text` skips the question; dry run and `-m -f -p` default
to `image`). Only the models supporting it are then offered (Ollama capabilities from
`/api/show`: `vision` for image, `completion` for text) and only the matching files
of `samples` (`image_extensions`: `.png`, `.jpg`, `.jpeg`, `.pdf`; `text_extensions`:
`.txt`, `.md`). With text input, the file content is appended to the prompt (after
an empty line) and no image is sent. The run report records it in `input`.

PDF pages are saved beside the PDF as `<file>.pdf-0000.png`, etc. If a page
is already selected from a previous run, the new rendering replaces it in the
task list, including its hash. Different filenames with identical content are
still separate inputs. Selected model and prompt names must each be unique.

## Prompts

Prompts are read from `prompts.yml` (list of `name` / `prompt`) and selected like
models and files; `-p|--all-prompts` selects them all (`./run.py -m -f -p` runs
without any question). Each result records the prompt `name`; `extract_text.py` and
`draw_bboxes.py` add it to their output file names.

For images, select **Image only (no prompt)** on its own or alongside other
prompts. The hub receives only an image part; Ollama receives the image with
empty content. Reports keep the prompt ID `empty` from `prompts.yml`. If no
blank prompt is configured, image mode adds one automatically. It is included
once in `-p`. Text mode still uses the configured prompts.

## ocr-bench dependencies installation

```.bash
$ sudo apt install python3-venv
$ python3 -m venv eval
$ source eval/bin/activate
$ pip install -r requirements.txt
```

## ocr_hub setup and starting

Run setup from the hub directory. It also downloads and extracts llama-swap.

```.bash
cd ocr_hub
```

Optional, for the `hy-mt3:30b` translation module only: install llama.cpp
(`curl -LsSf https://llama.app/install.sh | sh`), see `ocr_hub/README.md`.

Setup then start ocr_hub server
```.bash
./setup.sh
LLAMA_SWAP=llama-swap/llama-swap ./start.sh
```

## Run

Dry-run:
```.bash
$ ./run.py -d # or ./run.py --dry-run
```

Lists inputs and writes a run report with `dry_run: true` and one mock
response per model, file, prompt and iteration. Discovery still runs; if
services are unavailable, a mock model can be used. No models are loaded
or queried for inference. Task timings and VRAM allocations are left
unmeasured. The report can be passed to `compare.py evaluate`; its scores
are for testing the report pipeline only.

Regular run:
```.bash
$ ./run.py
```

Choose the input type without the question:
```.bash
$ ./run.py -t|--input text
```

Run each model several times (default: 1 iteration):
```.bash
$ ./run.py -i|--iterations 3
```

The model is loaded once, then the selected prompts and files are processed
`N` times. Each result records its `iteration` (starting at 1) and the model's
`run_time_spent` covers all iterations. `extract_text.py` and `draw_bboxes.py`
add `_iter<N>` to their output file names from the second iteration on.

Run processing with all available models or all files (of the selected input
type), or with all configured prompts:
```
  -t, --input {image,text}  Input type (default: asked, image for dry run or -m -f -p)
  -m, --all-models      Select all available models
  -f, --all-files       Select all available files
  -p, --all-prompts     Select all available prompts
  -w, --workers N       Limit concurrent requests per model (default: automatic)
```


## Run summary

`sum_result.py` summarizes a run report on stdout, without a ground truth:
run overview (files, prompts, models, iterations, OK / error / timeout counts),
one line per model (size, max VRAM, load and run time, results, mean / median /
max time per image of the successful results, mean answer length) and a
prompt x model matrix (OK results / results and mean time per image).
```.bash
$ ./sum_result.py -f run_results/1764686400_run_results.json
```
```
  -f, --result-file     Result file to summarize
  -m, --models          Comma-separated model names to keep (default: all)
  -p, --prompts         Comma-separated prompt names to keep (default: all)
  -e, --errors          Also list failed results (error/timeout)
  --md                  Markdown tables instead of plain text
```


## Comparison with a ground truth

Run reports can be scored against reference answers (EmbeddingGemma 2 cosine
similarity and fact-level precision / recall, BERTScore and SPICE, computed by ocr_hub's `embeddinggemma2:740m`,
`bertscore:561m` and `spice:lg` modules, pluggable metrics) with `./compare.py`, which
can also convert a run report into a ground truth (`report-to-gt`): see
[COMPARE.md](COMPARE.md) for usage and [GROUND_TRUTH.md](GROUND_TRUTH.md) for
the ground-truth format.


## Evaluation summary

`sum_eval.py` summarizes an evaluation report of `compare.py`
(`eval_results/<id>_comparison.json`) on stdout, like `sum_result.py` does for a run
report: evaluation overview (date, tool version, run reports, ground truth, failure
handling, result counts), metrics (primary value, values, direction, range and the
settings changing the scale: baseline rescaling, threshold, language, hub model),
one ranking of the models per prompt (rank, samples, OK and format OK rates, mean
time per image, mean ± std of every metric) and the mean rank of every model over
the prompts (ranks, not scores, as scores of different prompts are not comparable).
Ranks and counts are those of the report: filtering models or prompts does not
recompute them. Ranking follows the first selected metric.
```.bash
$ ./sum_eval.py -f eval_results/1796738612_comparison.json
```
```
  -f, --eval-file       Evaluation file to summarize
  -m, --models          Comma-separated model names to keep (default: all)
  -p, --prompts         Comma-separated prompt names to keep (default: all)
  -s, --metrics         Comma-separated metric names to keep (default: all)
  -a, --all-values      All values of each metric (e.g. precision, recall), not only the primary one
  -w, --warnings        Also list warnings and failed or badly formatted samples
  --md                  Markdown tables instead of plain text
```
