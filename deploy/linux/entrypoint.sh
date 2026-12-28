#!/usr/bin/env bash
set -euo pipefail

VENV="${VENV:-/opt/venv}"
APP_ROOT="${APP_ROOT:-/app}"
MARKER="$VENV/.dependencies-ready"

if [ ! -x "$VENV/bin/python" ]; then
    echo "[entrypoint] first run: creating venv at $VENV (this may take several minutes)"
    python -m venv "$VENV"
fi

EXPECTED=$(python -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()+b"rapidocr-onnxruntime==1.2.3").hexdigest()+":"+sys.implementation.cache_tag)' "$APP_ROOT/requirements-linux.txt")
if [ ! -f "$MARKER" ] || [ "$(cat "$MARKER")" != "$EXPECTED" ] || ! "$VENV/bin/python" "$APP_ROOT/tools/check_dependencies.py" "$APP_ROOT/requirements-linux.txt"; then
    echo "[entrypoint] installing or repairing dependencies"
    "$VENV/bin/python" -m pip install --default-timeout=300 -r "$APP_ROOT/requirements-linux.txt"
    "$VENV/bin/python" -m pip install --no-deps rapidocr-onnxruntime==1.2.3
    "$VENV/bin/python" "$APP_ROOT/tools/check_dependencies.py" "$APP_ROOT/requirements-linux.txt"
    printf '%s' "$EXPECTED" > "$MARKER.tmp"
    mv -f "$MARKER.tmp" "$MARKER"
    echo "[entrypoint] dependencies ready"
fi

exec "$VENV/bin/python" "$APP_ROOT/run.py"
