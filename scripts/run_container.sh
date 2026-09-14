#!/usr/bin/env bash

set -Eeuo pipefail

ROOT_DIR="$(
  cd "$(dirname "${BASH_SOURCE[0]}")/.."
  pwd
)"

cd "${ROOT_DIR}"

if [[ ! -f .env ]]; then
  echo "ERROR: ${ROOT_DIR}/.env does not exist."
  exit 1
fi

docker compose up -d --build

echo
echo "Container started."
echo "Health URL: http://127.0.0.1:8002/health"
echo
echo "Follow logs with:"
echo "  docker compose logs -f vision-service"
