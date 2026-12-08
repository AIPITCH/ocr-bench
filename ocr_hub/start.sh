#!/usr/bin/env bash

hub=$(pwd)
export OCR_HUB=${hub}

llama_swap_url="${LLAMA_SWAP_URL:-127.0.0.1:8080}"
llama_swap_bin="${LLAMA_SWAP:-llama-swap/llama-swap}"
ollama_frontend_url="${OLLAMA_FRONTEND_URL:-127.0.0.1:11435}"

"${llama_swap_bin}" -config "${hub}/llama-swap/config.yaml" -config-dir "${hub}/llama-swap/models.d" \
              -listen "${llama_swap_url}" -watch-config &
llama_swap_pid=$!
python3 "${hub}/ollama_api.py" --listen "${ollama_frontend_url}" --upstream "http://${llama_swap_url}" &
ollama_frontend_pid=$!

trap 'kill ${llama_swap_pid} ${ollama_frontend_pid} 2>/dev/null || true; wait 2>/dev/null || true' EXIT INT TERM
echo "llama-swap URL: http://${llama_swap_url} | Ollama frontend URL: http://${ollama_frontend_url}"
wait -n

