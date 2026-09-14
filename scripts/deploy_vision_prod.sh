#!/usr/bin/env bash

set -Eeuo pipefail

ROOT_DIR="$(
  cd "$(dirname "${BASH_SOURCE[0]}")/.."
  pwd
)"

cd "${ROOT_DIR}"

RESOURCE_GROUP="${RESOURCE_GROUP:-rg-terravision-platform-prod}"
ACR_NAME="${ACR_NAME:-acrterravisionprod}"
CONTAINER_APP_ENV="${CONTAINER_APP_ENV:-aca-terravision-prod-env}"
CONTAINER_APP_NAME="${CONTAINER_APP_NAME:-terravision-vision-ca}"
IMAGE_REPOSITORY="${IMAGE_REPOSITORY:-terravision-vision-service}"

TARGET_PORT="${TARGET_PORT:-8001}"
CPU="${VISION_PROD_CPU:-2.0}"
MEMORY="${VISION_PROD_MEMORY:-4Gi}"
MIN_REPLICAS="${VISION_PROD_MIN_REPLICAS:-1}"
MAX_REPLICAS="${VISION_PROD_MAX_REPLICAS:-1}"

VISION_DETECTOR="${VISION_DETECTOR:-grounding_dino}"
VISION_SEGMENTER="${VISION_SEGMENTER:-sam2_hiera_tiny}"
VISION_DEVICE="${VISION_DEVICE:-cpu}"
VISION_LOG_LEVEL="${VISION_LOG_LEVEL:-INFO}"
VISION_MAX_IMAGE_SIZE="${VISION_MAX_IMAGE_SIZE:-1600}"
VISION_TORCH_THREADS="${VISION_TORCH_THREADS:-2}"

TORCH_VERSION="${TORCH_VERSION:-2.7.1}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.22.1}"

STAMP="$(date -u +%Y%m%d%H%M%S)"
IMAGE_TAG="${VISION_IMAGE_TAG:-${STAMP}}"
REVISION_SUFFIX="vision-${STAMP}"

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "ERROR: required command not found: $1"
    exit 1
  fi
}

require_command az
require_command python3

if [[ ! -f Dockerfile ]]; then
  echo "ERROR: Dockerfile not found in ${ROOT_DIR}"
  exit 1
fi

if [[ ! -f .env ]]; then
  echo "ERROR: .env not found in ${ROOT_DIR}"
  exit 1
fi

VISION_API_KEY="$(
  python3 - <<'PY'
from pathlib import Path

path = Path(".env")

for raw_line in path.read_text().splitlines():
    line = raw_line.strip()

    if not line or line.startswith("#") or "=" not in line:
        continue

    key, value = line.split("=", 1)

    if key.strip() == "VISION_API_KEY":
        print(value.strip())
        break
PY
)"

if [[ -z "${VISION_API_KEY}" ]]; then
  echo "ERROR: VISION_API_KEY is missing from .env"
  exit 1
fi

if [[ "${VISION_API_KEY}" == "change-me" ]] || \
   [[ "${VISION_API_KEY}" == "replace-with-a-long-production-secret" ]]
then
  echo "ERROR: VISION_API_KEY still contains a placeholder value"
  exit 1
fi

echo "===== AZURE ACCOUNT ====="

az account show \
  --query '{
    subscription:id,
    subscriptionName:name,
    tenant:tenantId
  }' \
  --output json

echo
echo "===== VERIFY AZURE RESOURCES ====="

az group show \
  --name "${RESOURCE_GROUP}" \
  --query '{
    name:name,
    location:location
  }' \
  --output json

az acr show \
  --resource-group "${RESOURCE_GROUP}" \
  --name "${ACR_NAME}" \
  --query '{
    name:name,
    loginServer:loginServer,
    sku:sku.name,
    adminUserEnabled:adminUserEnabled
  }' \
  --output json

az containerapp env show \
  --resource-group "${RESOURCE_GROUP}" \
  --name "${CONTAINER_APP_ENV}" \
  --query '{
    name:name,
    location:location,
    id:id
  }' \
  --output json

ACR_LOGIN_SERVER="$(
  az acr show \
    --resource-group "${RESOURCE_GROUP}" \
    --name "${ACR_NAME}" \
    --query loginServer \
    --output tsv
)"

FULL_IMAGE="${ACR_LOGIN_SERVER}/${IMAGE_REPOSITORY}:${IMAGE_TAG}"

echo
echo "===== BUILD AND PUSH IMAGE ====="
echo "Image: ${FULL_IMAGE}"

az acr build \
  --resource-group "${RESOURCE_GROUP}" \
  --registry "${ACR_NAME}" \
  --image "${IMAGE_REPOSITORY}:${IMAGE_TAG}" \
  --file Dockerfile \
  --build-arg APP_PORT="${TARGET_PORT}" \
  --build-arg "TORCH_VERSION=${TORCH_VERSION}" \
  --build-arg "TORCHVISION_VERSION=${TORCHVISION_VERSION}" \
  .

echo
echo "===== VERIFY IMAGE IN ACR ====="

az acr repository show \
  --name "${ACR_NAME}" \
  --image "${IMAGE_REPOSITORY}:${IMAGE_TAG}" \
  --query '{
    repository:name,
    digest:digest,
    createdTime:createdTime,
    lastUpdateTime:lastUpdateTime
  }' \
  --output json

echo
echo "===== LOAD ACR CREDENTIALS ====="

ACR_USERNAME="$(
  az acr credential show \
    --resource-group "${RESOURCE_GROUP}" \
    --name "${ACR_NAME}" \
    --query username \
    --output tsv
)"

ACR_PASSWORD="$(
  az acr credential show \
    --resource-group "${RESOURCE_GROUP}" \
    --name "${ACR_NAME}" \
    --query 'passwords[0].value' \
    --output tsv
)"

if [[ -z "${ACR_USERNAME}" || -z "${ACR_PASSWORD}" ]]; then
  echo "ERROR: unable to retrieve ACR credentials"
  exit 1
fi

if az containerapp show \
  --resource-group "${RESOURCE_GROUP}" \
  --name "${CONTAINER_APP_NAME}" \
  >/dev/null 2>&1
then
  echo
  echo "===== UPDATE EXISTING VISION CONTAINER APP ====="

  az containerapp registry set \
    --resource-group "${RESOURCE_GROUP}" \
    --name "${CONTAINER_APP_NAME}" \
    --server "${ACR_LOGIN_SERVER}" \
    --username "${ACR_USERNAME}" \
    --password "${ACR_PASSWORD}" \
    --output none

  az containerapp secret set \
    --resource-group "${RESOURCE_GROUP}" \
    --name "${CONTAINER_APP_NAME}" \
    --secrets "vision-api-key=${VISION_API_KEY}" \
    --output none

  az containerapp update \
    --resource-group "${RESOURCE_GROUP}" \
    --name "${CONTAINER_APP_NAME}" \
    --image "${FULL_IMAGE}" \
    --cpu "${CPU}" \
    --memory "${MEMORY}" \
    --min-replicas "${MIN_REPLICAS}" \
    --max-replicas "${MAX_REPLICAS}" \
    --revision-suffix "${REVISION_SUFFIX}" \
    --set-env-vars \
      "APP_PORT=${TARGET_PORT}" \
      "VISION_API_KEY=secretref:vision-api-key" \
      "VISION_DETECTOR=${VISION_DETECTOR}" \
      "VISION_SEGMENTER=${VISION_SEGMENTER}" \
      "VISION_SEGMENTATION_ENABLED=true" \
      "VISION_DEVICE=${VISION_DEVICE}" \
      "VISION_LOG_LEVEL=${VISION_LOG_LEVEL}" \
      "VISION_MAX_IMAGE_SIZE=${VISION_MAX_IMAGE_SIZE}" \
      "VISION_TORCH_THREADS=${VISION_TORCH_THREADS}" \
      "HF_HOME=/models/huggingface" \
      "HUGGINGFACE_HUB_CACHE=/models/huggingface/hub" \
      "TRANSFORMERS_CACHE=/models/huggingface/transformers" \
      "TORCH_HOME=/models/torch" \
      "XDG_CACHE_HOME=/models/cache" \
    --output none

  az containerapp ingress enable \
    --resource-group "${RESOURCE_GROUP}" \
    --name "${CONTAINER_APP_NAME}" \
    --type internal \
    --target-port "${TARGET_PORT}" \
    --transport auto \
    --allow-insecure false \
    --output none
else
  echo
  echo "===== CREATE VISION CONTAINER APP ====="

  az containerapp create \
    --resource-group "${RESOURCE_GROUP}" \
    --name "${CONTAINER_APP_NAME}" \
    --environment "${CONTAINER_APP_ENV}" \
    --image "${FULL_IMAGE}" \
    --registry-server "${ACR_LOGIN_SERVER}" \
    --registry-username "${ACR_USERNAME}" \
    --registry-password "${ACR_PASSWORD}" \
    --ingress internal \
    --target-port "${TARGET_PORT}" \
    --transport auto \
    --allow-insecure false \
    --cpu "${CPU}" \
    --memory "${MEMORY}" \
    --min-replicas "${MIN_REPLICAS}" \
    --max-replicas "${MAX_REPLICAS}" \
    --revision-suffix "${REVISION_SUFFIX}" \
    --secrets "vision-api-key=${VISION_API_KEY}" \
    --env-vars \
      "APP_PORT=${TARGET_PORT}" \
      "VISION_API_KEY=secretref:vision-api-key" \
      "VISION_DETECTOR=${VISION_DETECTOR}" \
      "VISION_SEGMENTER=${VISION_SEGMENTER}" \
      "VISION_SEGMENTATION_ENABLED=true" \
      "VISION_DEVICE=${VISION_DEVICE}" \
      "VISION_LOG_LEVEL=${VISION_LOG_LEVEL}" \
      "VISION_MAX_IMAGE_SIZE=${VISION_MAX_IMAGE_SIZE}" \
      "VISION_TORCH_THREADS=${VISION_TORCH_THREADS}" \
      "HF_HOME=/models/huggingface" \
      "HUGGINGFACE_HUB_CACHE=/models/huggingface/hub" \
      "TRANSFORMERS_CACHE=/models/huggingface/transformers" \
      "TORCH_HOME=/models/torch" \
      "XDG_CACHE_HOME=/models/cache" \
    --output none
fi

echo
echo "===== WAIT FOR REVISION ====="

for attempt in $(seq 1 60); do
  RUNNING_STATUS="$(
    az containerapp show \
      --resource-group "${RESOURCE_GROUP}" \
      --name "${CONTAINER_APP_NAME}" \
      --query properties.runningStatus \
      --output tsv 2>/dev/null || true
  )"

  LATEST_READY_REVISION="$(
    az containerapp show \
      --resource-group "${RESOURCE_GROUP}" \
      --name "${CONTAINER_APP_NAME}" \
      --query properties.latestReadyRevisionName \
      --output tsv 2>/dev/null || true
  )"

  echo \
    "Attempt ${attempt}/60: status=${RUNNING_STATUS:-unknown}, readyRevision=${LATEST_READY_REVISION:-none}"

  if [[ "${RUNNING_STATUS}" == "Running" ]] && \
     [[ -n "${LATEST_READY_REVISION}" ]]
  then
    break
  fi

  sleep 10
done

echo
echo "===== CONTAINER APP STATUS ====="

az containerapp show \
  --resource-group "${RESOURCE_GROUP}" \
  --name "${CONTAINER_APP_NAME}" \
  --query '{
    name:name,
    location:location,
    provisioningState:properties.provisioningState,
    runningStatus:properties.runningStatus,
    fqdn:properties.configuration.ingress.fqdn,
    externalIngress:properties.configuration.ingress.external,
    targetPort:properties.configuration.ingress.targetPort,
    latestRevision:properties.latestRevisionName,
    latestReadyRevision:properties.latestReadyRevisionName,
    minReplicas:properties.template.scale.minReplicas,
    maxReplicas:properties.template.scale.maxReplicas,
    cpu:properties.template.containers[0].resources.cpu,
    memory:properties.template.containers[0].resources.memory,
    image:properties.template.containers[0].image
  }' \
  --output json

VISION_FQDN="$(
  az containerapp show \
    --resource-group "${RESOURCE_GROUP}" \
    --name "${CONTAINER_APP_NAME}" \
    --query properties.configuration.ingress.fqdn \
    --output tsv
)"

VISION_ENDPOINT="https://${VISION_FQDN}"

echo
echo "===== RECENT LOGS ====="

az containerapp logs show \
  --resource-group "${RESOURCE_GROUP}" \
  --name "${CONTAINER_APP_NAME}" \
  --type console \
  --tail 100 || true

echo
echo "===== VALIDATE FROM INSIDE CONTAINER ====="

az containerapp exec \
  --resource-group "${RESOURCE_GROUP}" \
  --name "${CONTAINER_APP_NAME}" \
  --command "python -c \"import json,urllib.request; print(json.dumps(json.load(urllib.request.urlopen('http://127.0.0.1:${TARGET_PORT}/health', timeout=20)), indent=2))\""

az containerapp exec \
  --resource-group "${RESOURCE_GROUP}" \
  --name "${CONTAINER_APP_NAME}" \
  --command "python -c \"import json,urllib.request; print(json.dumps(json.load(urllib.request.urlopen('http://127.0.0.1:${TARGET_PORT}/detector/status', timeout=20)), indent=2))\""

az containerapp exec \
  --resource-group "${RESOURCE_GROUP}" \
  --name "${CONTAINER_APP_NAME}" \
  --command "python -c \"import json,urllib.request; print(json.dumps(json.load(urllib.request.urlopen('http://127.0.0.1:${TARGET_PORT}/segmenter/status', timeout=20)), indent=2))\""

echo
echo "========================================================"
echo "VISION SERVICE DEPLOYED"
echo "========================================================"
echo
echo "Container App: ${CONTAINER_APP_NAME}"
echo "Image:         ${FULL_IMAGE}"
echo "Internal URL:  ${VISION_ENDPOINT}"
echo
echo "Backend production settings to add later:"
echo
echo "VISION_SERVICE_URL=${VISION_ENDPOINT}"
echo "VISION_SERVICE_TIMEOUT_SECONDS=180"
echo "VISION_SERVICE_API_KEY=<same secret stored in Vision Container App>"
echo
echo "The API key value has intentionally not been printed."
