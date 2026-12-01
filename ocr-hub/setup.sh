#!/usr/bin/env bash
# Create / update every model environment.   ./setup.sh [model ...]
set -euo pipefail
HUB="$(cd "$(dirname "$0")" && pwd)"
cd "$HUB/models"
targets=("$@"); [ ${#targets[@]} -eq 0 ] && targets=($(ls -d */ | tr -d / | grep -v '^_'))
for m in "${targets[@]}"; do
  echo "==> $m"
  (cd "$m" && uv sync)          # one isolated .venv per model folder
done
echo
echo "Start the hub with:"
echo "  OCR_HUB=$HUB llama-swap -config $HUB/llama-swap/config.yaml -config-dir $HUB/llama-swap/models.d -listen 127.0.0.1:8080"
echo "Ollama-style model listing (optional):"
echo "  python3 $HUB/ollama_api.py --listen 127.0.0.1:11435 --upstream http://127.0.0.1:8080"
