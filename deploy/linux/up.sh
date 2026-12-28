#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

case "${1:-thin}" in
  thin) docker compose up -d ;;
  full) docker compose -f docker-compose.full.yml up -d ;;
  *) echo "usage: ./up.sh [thin|full]"; exit 2 ;;
esac

echo "waiting for /ready ..."
for i in $(seq 1 180); do
  if curl -fsS --max-time 5 http://127.0.0.1:15666/ready >/dev/null 2>&1; then
    curl -sS --max-time 5 http://127.0.0.1:15666/ready
    echo
    exit 0
  fi
  sleep 5
done
echo "readiness check timeout; see: docker compose logs solver"
exit 1
