#!/usr/bin/env python

from ollama import Client
from pathlib import Path
from pprint import pprint as pp
import sys
import argparse
import json
import datetime
import itertools
import requests
import questionary
from httpx import TimeoutException
from hashlib import sha256
from pynvml import *
import base64
import mimetypes
from types import SimpleNamespace
from tqdm import trange
import pymupdf
import yaml
from PIL import Image, ImageDraw


#### parameters
samples_dir = "samples"
run_results_dir = "run_results"
image_extensions = ['.png', '.jpg', '.jpeg', '.pdf']
text_extensions = ['.txt', '.md']
input_types = ['image', 'text']
pdf_zoom_factor = 2.0

ollama_url = "http://localhost:11434"
ollama_timeout = 240
ollama_loader_timeout = 120

ocr_hub_url = "http://localhost:11435"
ocr_hub_loader_timeout = 900  # first start may download weights from Hugging Face
ocr_hub_suffix = "@ocr_hub"   # appended to ocr_hub model names
hub_text_only = set()         # hub models with text input only (filled by get_ocr_hub_models)
prompts_file = "prompts.yml"

#### function definitions
def get_ollama_version() -> str:
    try:
        response = requests.get(ollama_url + "/api/version")
    except requests.ConnectionError as e:
        print("Can't connect to Ollama instance!")
        sys.exit(1)

    if response.status_code != 200:
        print("\nCannot version from Ollama server, exiting...")
        sys.exit(1)

    version = response.json()['version']

    return version


def get_available_models() -> list:
    # get list of models
    try:
        response = requests.get(ollama_url + "/api/tags")
    except requests.ConnectionError as e:
        print("Can't connect to Ollama instance!")
        sys.exit(1)
    
    if response.status_code != 200:
        print("\nCannot get list of models from Ollama, exiting...")
        sys.exit(1)
    
    models = response.json()['models']
    
    if len(models) < 1:
        print("\nNo models available, exiting...")
        sys.exit(1)

    for model in models:
        # /api/tags has no capabilities, /api/show has them (e.g. ['completion', 'vision'])
        response = requests.post(ollama_url + "/api/show", json = {"model": model['model']})
        model['capabilities'] = response.json().get('capabilities', ['completion', 'vision'])

    return models


def get_ocr_hub_models() -> list:
    # same /api/tags format as Ollama; names are tagged with ocr_hub_suffix
    try:
        response = requests.get(ocr_hub_url + "/api/tags")
    except requests.ConnectionError as e:
        print("Can't connect to ocr_hub instance!")
        sys.exit(1)

    if response.status_code != 200:
        print("\nCannot get list of models from ocr_hub, exiting...")
        sys.exit(1)

    # models with the 'comparison' capability (e.g. bertscore) are only for compare.py
    models = [model for model in response.json()['models'] if 'comparison' not in model.get('capabilities', [])]
    for model in models:
        model['hub_id'] = model['model']
        if 'vision' not in model.get('capabilities', ['vision']):
            hub_text_only.add(model['model'])
        model['name'] = model['model'] = model['model'] + ocr_hub_suffix
    return models


def is_hub_model(model_name: str) -> bool:
    return model_name.endswith(ocr_hub_suffix)


def hub_id(model_name: str) -> str:
    return model_name[:-len(ocr_hub_suffix)]


def supports_input(model: dict, input_type: str) -> bool:
    if input_type == 'image':
        return 'vision' in model.get('capabilities', ['vision'])
    if is_hub_model(model['model']):
        return hub_id(model['model']) in hub_text_only   # other ocr_hub models are OCR (image) only
    return 'completion' in model.get('capabilities', ['completion'])


def hub_chat(model_name: str, prompt: str, image: Path):
    content = []
    if image is not None:   # text input: the file content is already in the prompt
        mime = mimetypes.guess_type(str(image))[0] or "image/png"
        content = [{"type": "image_url", "image_url": {"url": "data:{};base64,{}".format(
            mime, base64.b64encode(Path(image).read_bytes()).decode())}}]
    if prompt.strip():
        content.append({"type": "text", "text": prompt})
    response = requests.post(ocr_hub_url + "/v1/chat/completions", timeout = ollama_timeout, json = {
        "model": hub_id(model_name),
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "seed": 42,
    })
    response.raise_for_status()
    body = response.json()
    # same shape as the ollama client's response (response.message.content)
    return SimpleNamespace(message = SimpleNamespace(content = body['choices'][0]['message']['content']),
                           ocr = body.get('ocr'))


def list_models(models: list) -> None:
    for i in range(len(models)):
        print("    [" + str(i) + "] " + models[i]['name'])


def get_list_of_files(samples_dir: str, extensions: list) -> list:
    samples_path = Path(samples_dir)
    samples_path = samples_path.expanduser()
    
    files = [
        { 'path': path, 'hash': sha256(path.read_bytes()).hexdigest() }
        for path in samples_path.glob('*')
        if path.is_file() and path.suffix.lower() in extensions
    ]

    files = sorted(files, key=lambda file: file['path'].name)

    if len(files) < 1:
        print("\nNo files to process, exiting...")
        sys.exit(1)
    return files


def get_prompts(prompts_file: str) -> list:
    with open(prompts_file) as f:
        prompts = yaml.safe_load(f) or []
    if len(prompts) < 1:
        print("\nNo prompts available, exiting...")
        sys.exit(1)
    return prompts


def list_prompts(prompts: list) -> None:
    for i in range(len(prompts)):
        print("    [" + str(i) + "] " + prompts[i]['name'])


def list_files(files: list) -> None:
    for i in range(len(files)):
        print("    [" + str(i) + "] " + files[i]['path'].name + " (SHA256: " + files[i]['hash'] + ")")


def convert_pdfs(files: list, zoom_factor: int) -> list:
    zoom_x = zoom_factor
    zoom_y = zoom_x
    mat = pymupdf.Matrix(zoom_x, zoom_y)

    pdfs = [file for file in files if file['path'].suffix.lower() in ['.pdf']]

    if not pdfs:
        return files

    print("Converting PDFs ...")

    for pdf in pdfs:
        doc = list(pymupdf.open(pdf['path']))

        for _ in trange(len(doc), desc="Processing {} ".format(pdf['path'].name)):
            page = doc.pop(0)
            pix = page.get_pixmap(matrix=mat)
            page_image_name = "{}-{:04d}.png".format(pdf['path'], page.number)
            pix.save(page_image_name)
            page_image = Path(page_image_name)
            files.append({'path': page_image, 'hash': sha256(page_image.read_bytes()).hexdigest()})
        files = [file for file in files if file['hash'] != pdf['hash']]

    print('done')
    return files


def get_ollama_clients() -> list:
    return [
            Client(
                host = ollama_url,
                timeout = ollama_timeout
            ),
            Client(
                host = ollama_url,
                timeout = ollama_loader_timeout
            )
    ]


def unload_models(model_to_keep: str, loader: Client) -> None:
    # use empty string in model_to_keep to unload all models
    if ocr_hub_url:
        # llama-swap unloads all its models at once; load times are measured cold
        print('Unloading ocr_hub models (if any)')
        requests.get(ocr_hub_url + "/unload")
    ps = loader.ps()
    already_found = False
    for i in ps.models:
        if i['name'] != model_to_keep or already_found:
            print('Unloading ' + i['name'] + " (if unused)")
            loader.generate(model = i['name'], prompt = "", keep_alive = 0)
        else:
            already_found = True


def load_model(model_name: str, loader: Client) -> (datetime.datetime, int):
    model_load_begin_time = datetime.datetime.now()
    if is_hub_model(model_name):
        # llama-swap starts the model and answers once its /health is OK
        requests.get("{}/upstream/{}/health".format(ocr_hub_url, hub_id(model_name)),
                     timeout = ocr_hub_loader_timeout).raise_for_status()
        return datetime.datetime.now() - model_load_begin_time, None
    loader.generate(model = model_name, prompt = "")
    model_load_time_spent = datetime.datetime.now() - model_load_begin_time
    ps = loader.ps()
    return model_load_time_spent, ps['models'][0].size_vram


def write_results(results: dict) -> None:
    if len(results) != 0:
        ts = datetime.datetime.now().strftime('%s')
        filename = "{}_run_results.json".format(ts)
        with open("{}/{}".format(run_results_dir, filename), "w") as results_file:
            results_file.write(json.dumps(results))
        print("\nRun results written to {}/{}".format(run_results_dir, filename))
    else:
        print("\nNo results to save")


def pynvml_init() -> None:
    nvmlInit()
    print("Nvidia driver Version: {}".format(nvmlSystemGetDriverVersion()))
    print("Available device(s):")
    deviceCount = nvmlDeviceGetCount()
    for i in range(deviceCount):
        handle = nvmlDeviceGetHandleByIndex(i)
        info = nvmlDeviceGetMemoryInfo(handle)
        print('\tDevice {} : {} /Total mem: {:.2f}GB /Used mem: {:.2f}GB /Free mem: {:.2f}GB'.format(i, nvmlDeviceGetName(handle), info.total/pow(1024,3), info.used/pow(1024,3), info.free/pow(1024,3)))
    print()


parser = argparse.ArgumentParser()
parser.add_argument("-d", "--dry-run", help = "Dry run, only list files & models", action = "store_true")
parser.add_argument("-m", "--all-models", help = "Select all models", action = "store_true")
parser.add_argument("-f", "--all-files", help = "Select all files", action = "store_true")
parser.add_argument("-p", "--all-prompts", help = "Select all prompts", action = "store_true")
parser.add_argument("-t", "--input", help = "Input type: image or text (default: asked, image for dry run or -m -f -p)", choices = input_types)
parser.add_argument("-i", "--iterations", help = "Number of times each model is run (default: 1)", nargs='?', const=1, type=int)
args = parser.parse_args()

iterations = 1
if args.iterations:
    iterations = args.iterations

chat_client, loader = get_ollama_clients()

results = {}
def main() -> int:

    ollama_version = get_ollama_version()
    models = get_available_models()
    models += get_ocr_hub_models()
    if len(models) < 1:
        print("\nNo models available, exiting...")
        sys.exit(1)
    prompts = get_prompts(prompts_file)

    print("########")
    if ollama_version:
        print("Ollama version: {}".format(ollama_version))
    print("ocr_hub: {}".format(ocr_hub_url))
    pynvml_init()

    if args.dry_run:
        print("Dry run mode...\n")

    input_type = args.input
    if not input_type:
        input_type = 'image'

    models = [model for model in models if supports_input(model, input_type)]
    if len(models) < 1:
        print("\nNo models available for {} input, exiting...".format(input_type))
        sys.exit(1)
    files = get_list_of_files(samples_dir, image_extensions if input_type == 'image' else text_extensions)

    if (args.all_files and args.all_models and args.all_prompts) or args.dry_run:
        print("########")
        print("Input: {}".format(input_type))
        print("Available model(s):")
        list_models(models)

        print("\n########")
        print("File(s) to be considered:")
        list_files(files)

        print("\n########")
        print("Prompt(s) to be considered:")
        list_prompts(prompts)
        print()

    if not args.all_models and not args.dry_run:
        selected_models = questionary.checkbox(
            "Select models:",
            choices=[model['model'] for model in models],
        ).ask()
        models = [model for model in models if model['model'] in selected_models]
        if len(models) < 1:
            print("\nNo models selected, exiting...")
            sys.exit(1)

    if not args.all_files and not args.dry_run:
        selected_files = questionary.checkbox(
            "Select files:",
            choices=[file['path'].name for file in files],
        ).ask()
        files = [file for file in files if file['path'].name in selected_files]
        if len(files) < 1:
            print("\nNo files selected, exiting...")
            sys.exit(1)

    if not args.all_prompts and not args.dry_run:
        selected_prompts = questionary.checkbox(
            "Select prompts:",
            choices=[prompt['name'] for prompt in prompts],
        ).ask()
        prompts = [prompt for prompt in prompts if prompt['name'] in selected_prompts]
        if len(prompts) < 1:
            print("\nNo prompts selected, exiting...")
            sys.exit(1)

    if args.dry_run:
        sys.exit(0)

    files = convert_pdfs(files, pdf_zoom_factor)
    
    results["files"] = [
        { 'filename': file['path'].name, 'filepath': str(file['path'].parents[0]), 'filehash': file['hash'] }
        for file in files
    ]

    results["input"] = input_type
    results["models"] = models
    results["prompts"] = prompts
    results["results"] = []
    for model in models:
        model_name = model['model']
        unload_models(model_name, loader)
        sys.stdout.write("\nLoading " + model_name + " ...")
        model_load_time_spent, vram_usage = load_model(model_name, loader)
        sys.stdout.write("done")
        sys.stdout.write("\n{} loaded in {}\n".format(model_name, model_load_time_spent))
        model_begin_time = datetime.datetime.now()
        for iteration, prompt in itertools.product(range(1, iterations + 1), prompts):
            for file in files:
                current_result = {'model': model_name, 'vram_usage': vram_usage, 'file': file['path'].name, 'prompt': prompt['name'], 'iteration': iteration}
                print("Processing " + file['path'].name + " with " + model_name + " (prompt: {}, iteration: {}/{})".format(prompt['name'], iteration, iterations))
            
                current_result['status'] = 'ok'
                image_begin_time = datetime.datetime.now()
                current_result['start_time'] = image_begin_time.strftime('%Y/%m/%d %H:%M:%S.%f')
                try:
                    content, images = prompt['prompt'], [file['path']]
                    if input_type == 'text':
                        content, images = prompt['prompt'] + "\n\n" + file['path'].read_text(), []
                    if is_hub_model(model_name):
                        response = hub_chat(model_name, content, images[0] if images else None)
                        if response.ocr:
                            current_result['ocr_hub_response'] = response.ocr
                    else:
                        response = chat_client.chat(
                            model = model_name,
                            messages = [
                                {
                                    'role': 'user',
                                    'content': content,
                                    'images': images,
                                    'temperature': 0,
                                    'seed': 42
                                }
                            ],
                        )
                except (TimeoutException, requests.Timeout):
                    print("Timeout!")
                    current_result['status'] = 'timeout'
                except Exception as e:
                    print("Error!")
                    current_result['status'] = 'error'
                    current_result['error_message'] = repr(e)
    
                image_time_spent = datetime.datetime.now() - image_begin_time
                print("Time spent on this image: ", image_time_spent)
                current_result['image_time_spent'] = image_time_spent.total_seconds()
                if current_result['status'] == 'ok':
                    try:
                        json_response = json.loads(response.message.content)
                        current_result['model_response'] = json_response
                        items = json_response['items']
                        model_response_bboxes = [ item['bbox'] for item in items ]
                    except:
                        print("No valid JSON structure found in response")
                        current_result['model_response'] = response.message.content

                results['results'].append(current_result)

        model_time_spent = datetime.datetime.now() - model_begin_time
        print("Time spent running this model: ", model_time_spent)
        model['run_time_spent'] = model_time_spent.total_seconds()
        model['load_time_spent'] = model_load_time_spent.total_seconds()
    
    # unload all running models
    unload_models("", loader)
    
    write_results(results)
    return 0


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        write_results(results)
        unload_models("", loader)
        print('Interrupted!')
        sys.exit(1)
