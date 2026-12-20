#!/usr/bin/env bash
set -eu

cd "$(dirname "$0")"
if [ ! -x .venv/bin/ocrserve ]; then
    echo "Setting up the Molmo3-8B environment..." >&2
    uv sync --no-active --project .
fi
exec .venv/bin/ocrserve --app-dir "$PWD" --backend backend:Molmo3Backend "$@"
