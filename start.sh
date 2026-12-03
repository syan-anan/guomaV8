#!/usr/bin/env bash
# Captcha Solver — Linux/macOS launcher
# Usage: ./start.sh          (install then run)
#        ./start.sh --no-install
set -euo pipefail
cd "$(dirname "$0")"

PY=./.venv/bin/python
NOINSTALL=0
[ "${1:-}" = "--no-install" ] && NOINSTALL=1

if [ ! -x "$PY" ]; then
  echo "[start] creating virtualenv ..."
  python3 -m venv .venv
  NOINSTALL=0
fi

if [ "$NOINSTALL" -eq 0 ]; then
  echo "[start] installing runtime dependencies ..."
  "$PY" -m pip install --upgrade pip -q
  "$PY" -m pip install -r requirements-runtime.txt -q
fi

echo "[start] launching service ..."
exec "$PY" run.py
