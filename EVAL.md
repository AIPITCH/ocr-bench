# Evaluation tool

## Two model sources

Models come from both Ollama (`ollama_url`, default `http://localhost:11434`) and
ocr_hub (`ocr_hub_url`, default `http://localhost:11435`, i.e. ocr_hub's
`ollama_api.py`); both URLs are set at the top of `run.py` and both
instances must be reachable.
ocr_hub models show up as `<model>@ocr_hub` (e.g. `teleocr:photo@ocr_hub`). Their
VRAM usage is not reported (`null`).
Text-only ocr_hub models (the `hy-mt3` translation model) are only offered for
text input, the other ocr_hub models (OCR) only for image input. ocr_hub's
`embeddinggemma2` module is not listed, and its `bertscore` and `spice` modules have
the `comparison` capability, which `run.py` skips: all three are only used by `compare.py`.

## Input

`run.py` first asks for the input type, `image` or `text`, like models, files and
prompts (`-t|--input image|text` skips the question; dry run and `-m -f -p` default
to `image`). Only the models supporting it are then offered (Ollama capabilities from
`/api/show`: `vision` for image, `completion` for text) and only the matching files
of `samples` (`image_extensions`: `.png`, `.jpg`, `.jpeg`, `.pdf`; `text_extensions`:
`.txt`, `.md`). With text input, the file content is appended to the prompt (after
an empty line) and no image is sent. The run report records it in `input`.

## Prompts

Prompts are read from `prompts.yml` (list of `name` / `prompt`) and selected like
models and files; `-p|--all-prompts` selects them all (`./run.py -m -f -p` runs
without any question). Each result records the prompt `name`; `extract_text.py` and
`draw_bboxes.py` add it to their output file names.

## ocr-bench dependencies installation

```.bash
$ sudo apt install python3-venv
$ python3 -m venv eval
$ source eval/bin/activate
$ pip install -r requirements.txt
```

## ocr_hub setup and starting

Download and untar llama-swap

```.bash
cd ocr_hub
wget https://github.com/mostlygeek/llama-swap/releases/download/v278/llama-swap_278_linux_amd64.tar.gz
tar xvzf llama-swap_278_linux_amd64.tar.gz -C llama-swap llama-swap
```

Optional, for the `hy-mt3` translation module only: install llama.cpp
(`curl -LsSf https://llama.app/install.sh | sh`), see `ocr_hub/README.md`.

Setup then start ocr_hub server
```.bash
./setup.sh
LLAMA_SWAP=llama-swap/llama-swap ./start.sh
```

## Run

Dry-run:
```.bash
$ ./run.py -d|--dry-run
```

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
similarity and fact-level precision / recall, BERTScore and SPICE, computed by ocr_hub's `embeddinggemma2`,
`bertscore` and `spice` modules, pluggable metrics) with `./compare.py`, which
can also convert a run report into a ground truth (`report-to-gt`): see
[COMPARE.md](COMPARE.md) for usage and [GROUND_TRUTH.md](GROUND_TRUTH.md) for
the ground-truth format.
