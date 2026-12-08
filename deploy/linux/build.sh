#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

case "${1:-thin}" in
  thin) DOCKER_BUILDKIT=1 docker compose build ;;
  full) DOCKER_BUILDKIT=1 docker compose -f docker-compose.full.yml build ;;
  *) echo "usage: ./build.sh [thin|full]"; exit 2 ;;
esac

docker image ls syandav8
