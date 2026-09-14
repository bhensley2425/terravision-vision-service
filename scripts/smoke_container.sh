#!/usr/bin/env bash

set -Eeuo pipefail

BASE_URL="${VISION_CONTAINER_URL:-http://127.0.0.1:8002}"
MAX_ATTEMPTS="${VISION_HEALTH_ATTEMPTS:-60}"
SLEEP_SECONDS="${VISION_HEALTH_INTERVAL_SECONDS:-5}"

echo "Waiting for ${BASE_URL}/health"

healthy=0

for ((attempt = 1; attempt <= MAX_ATTEMPTS; attempt++)); do
  if curl \
    --silent \
    --show-error \
    --fail \
    --max-time 10 \
    "${BASE_URL}/health" \
    >/tmp/terravision-vision-health.json 2>/dev/null
  then
    healthy=1
    break
  fi

  echo "Attempt ${attempt}/${MAX_ATTEMPTS}: service not ready"
  sleep "${SLEEP_SECONDS}"
done

if [[ "${healthy}" -ne 1 ]]; then
  echo
  echo "ERROR: Vision Service did not become healthy."
  echo
  docker compose ps || true
  docker compose logs --tail=200 vision-service || true
  exit 1
fi

echo
echo "===== HEALTH ====="
python3 -m json.tool </tmp/terravision-vision-health.json

echo
echo "===== VERSION ====="
curl \
  --silent \
  --show-error \
  --fail \
  --max-time 15 \
  "${BASE_URL}/version" \
  | python3 -m json.tool

echo
echo "===== DETECTOR STATUS ====="
curl \
  --silent \
  --show-error \
  --fail \
  --max-time 15 \
  "${BASE_URL}/detector/status" \
  | python3 -m json.tool

echo
echo "===== SEGMENTER STATUS ====="
curl \
  --silent \
  --show-error \
  --fail \
  --max-time 15 \
  "${BASE_URL}/segmenter/status" \
  | python3 -m json.tool

echo
echo "===== CONTAINER STATUS ====="
docker compose ps

echo
echo "Vision container smoke test passed."
