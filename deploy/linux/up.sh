#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

case "${1:-thin}" in
  thin) docker compose up -d ;;
  full) docker compose -f docker-compose.full.yml up -d ;;
  *) echo "usage: ./up.sh [thin|full]"; exit 2 ;;
esac

echo "waiting for /health ..."
for i in $(seq 1 180); do
  if curl -fsS http://127.0.0.1:15666/health >/dev/null 2>&1; then
    curl -sS http://127.0.0.1:15666/health
    echo
    exit 0
  fi
  sleep 5
done
echo "health check timeout; see: docker logs syandav8"
exit 1
