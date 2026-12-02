#!/usr/bin/env bash
# Start llama-swap and the Ollama-style frontend together.   ./start.sh
# Env overrides: SWAP_LISTEN (127.0.0.1:8080), OLLAMA_LISTEN (127.0.0.1:11435), LLAMA_SWAP (llama-swap)
# Ctrl-C (or either process exiting) stops both.
set -euo pipefail
HUB="$(cd "$(dirname "$0")" && pwd)"
echo $HUB
export OCR_HUB="$HUB"
SWAP_LISTEN="${SWAP_LISTEN:-127.0.0.1:8080}"
OLLAMA_LISTEN="${OLLAMA_LISTEN:-127.0.0.1:11435}"
LLAMA_SWAP="${LLAMA_SWAP:-llama-swap/llama-swap}"

"$LLAMA_SWAP" -config "$HUB/llama-swap/config.yaml" -config-dir "$HUB/llama-swap/models.d" \
              -listen "$SWAP_LISTEN" -watch-config &
SWAP_PID=$!
python3 "$HUB/ollama_api.py" --listen "$OLLAMA_LISTEN" --upstream "http://$SWAP_LISTEN" &
API_PID=$!

trap 'kill $SWAP_PID $API_PID 2>/dev/null || true; wait 2>/dev/null || true' EXIT INT TERM
echo "llama-swap: http://$SWAP_LISTEN  |  Ollama-style API: http://$OLLAMA_LISTEN"
wait -n
