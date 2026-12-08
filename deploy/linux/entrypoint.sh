#!/usr/bin/env bash
set -euo pipefail

VENV=/opt/venv

if [ ! -x "$VENV/bin/python" ]; then
    echo "[entrypoint] first run: creating venv at $VENV (this may take several minutes)"
    python -m venv "$VENV"
    "$VENV/bin/pip" install --upgrade pip
    "$VENV/bin/pip" install --default-timeout=300 -r /app/requirements-linux.txt
    "$VENV/bin/pip" install --no-deps rapidocr-onnxruntime==1.2.3
    echo "[entrypoint] venv ready"
fi

exec "$VENV/bin/python" /app/run.py
