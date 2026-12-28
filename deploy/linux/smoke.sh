#!/usr/bin/env bash
set -euo pipefail
BASE="${1:-http://127.0.0.1:15666}"

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
exec "${PYTHON:-python3}" "$ROOT/tools/smoke.py" --base-url "$BASE"
