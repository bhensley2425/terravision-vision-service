#!/usr/bin/env bash

set -Eeuo pipefail

ROOT_DIR="$(
  cd "$(dirname "${BASH_SOURCE[0]}")/.."
  pwd
)"

cd "${ROOT_DIR}"

IMAGE_NAME="${VISION_IMAGE_NAME:-terravision-vision-service}"
IMAGE_TAG="${VISION_IMAGE_TAG:-local}"
TORCH_VERSION="${TORCH_VERSION:-2.7.1}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.22.1}"

echo "Building ${IMAGE_NAME}:${IMAGE_TAG}"
echo "PyTorch CPU version: ${TORCH_VERSION}"
echo "Torchvision CPU version: ${TORCHVISION_VERSION}"

docker build \
  --build-arg APP_PORT=8001 \
  --build-arg "TORCH_VERSION=${TORCH_VERSION}" \
  --build-arg "TORCHVISION_VERSION=${TORCHVISION_VERSION}" \
  --tag "${IMAGE_NAME}:${IMAGE_TAG}" \
  .
