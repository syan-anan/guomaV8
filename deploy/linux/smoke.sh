#!/usr/bin/env bash
set -euo pipefail
BASE="${1:-http://127.0.0.1:15666}"

echo "[1/3] /health"
curl -fsS "$BASE/health"; echo

echo "[2/3] /ready"
curl -fsS "$BASE/ready"; echo

echo "[3/3] /types"
N=$(curl -fsS "$BASE/types" | grep -o '"code"' | wc -l)
echo "types=$N/26"
[ "$N" -eq 26 ]
echo "OK"
