#!/usr/bin/env bash

hub=$(pwd)

pushd models
for model in $(ls -1 | grep -v ^_ | grep -v disabled$); do
    pushd ${model}
    uv sync --no-active
    popd
done
popd

llama_swap_version=283
wget https://github.com/mostlygeek/llama-swap/releases/download/v${llama_swap_version}/llama-swap_${llama_swap_version}_linux_amd64.tar.gz -O llama-swap_${llama_swap_version}_linux_amd64.tar.gz
tar xvzf llama-swap_${llama_swap_version}_linux_amd64.tar.gz -C llama-swap llama-swap

echo
echo "Start the hub and the Ollama-style frontend with:"
echo "  OCR_HUB=${hub} llama-swap -config ${hub}/llama-swap/config.yaml -config-dir ${hub}/llama-swap/models.d -listen 127.0.0.1:8080"
echo "  python3 ${hub}/ollama_api.py --listen 127.0.0.1:11435 --upstream http://127.0.0.1:8080"
