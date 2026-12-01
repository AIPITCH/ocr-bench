# Evaluation tool

## Two model sources

Models come from both Ollama (`ollama_url`, default `http://localhost:11434`) and
ocr-hub (`ocr_hub_url`, default `http://localhost:11435`, i.e. ocr-hub's
`ollama_api.py`); both URLs are set at the top of `run.py` and both
instances must be reachable.
ocr-hub models show up as `<model>@ocr-hub` (e.g. `teleocr:photo@ocr-hub`). Their
VRAM usage is not reported (`null`).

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

## ocr-hub setup and starting

Download and untar llama-swap

```.bash
wget https://github.com/mostlygeek/llama-swap/releases/download/v278/llama-swap_278_linux_amd64.tar.gz
tar xvzf llama-swap_278_linux_amd64.tar.gz -C llama-swap llama-swap
```

Setup then start ocr-hub server
```.bash
cd ocr-hub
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

