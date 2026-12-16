#!/usr/bin/env bash
# Safe, repeatable Azure Container Apps deploy for thorp-dash + thorp-coordinator.
#
# Usage:
#   ./scripts/deploy_azure.sh                 # lint + test + build thorp-dash:<sha> + roll out dash & coordinator
#   ./scripts/deploy_azure.sh --with-cuda     # also build & push nothingup-cuda:cu128 to ACR
#   ./scripts/deploy_azure.sh --skip-tests    # skip local ruff/pytest (CI already verified)
#
# Never prints secrets (`thorp-pg`, Vast API keys, Azure SAS URLs, SSH keys).

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

ACR_NAME="${ACR_NAME:-acrdemitonstaging}"
RESOURCE_GROUP="${RESOURCE_GROUP:-rg-nothingup-aue}"
DASH_APP="${DASH_APP:-thorp-dash}"
COORD_APP="${COORD_APP:-thorp-coordinator}"
WITH_CUDA=0
SKIP_TESTS=0

for arg in "$@"; do
  case "$arg" in
    --with-cuda) WITH_CUDA=1 ;;
    --skip-tests) SKIP_TESTS=1 ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
  if [ -x "$ROOT_DIR/.venv/bin/python" ]; then
    PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

SHORT_SHA="$(git rev-parse --short=8 HEAD)"
IMAGE_TAG="${ACR_NAME}.azurecr.io/thorp-dash:${SHORT_SHA}"

if [ "$SKIP_TESTS" -eq 0 ]; then
  echo "==> [1/5] Running ruff check & pytest..."
  if [ -x "$ROOT_DIR/.venv/bin/ruff" ]; then
    "$ROOT_DIR/.venv/bin/ruff" check src tests
  elif command -v uv >/dev/null 2>&1; then
    uvx ruff check src tests
  else
    "$PYTHON_BIN" -m ruff check src tests
  fi
  "$PYTHON_BIN" -m pytest -q
else
  echo "==> [1/5] Skipping local ruff/pytest (--skip-tests)"
fi

echo "==> [2/5] Building ${IMAGE_TAG} in ACR (${ACR_NAME})..."
az acr build \
  --registry "$ACR_NAME" \
  --image "thorp-dash:${SHORT_SHA}" \
  --image "thorp-dash:latest" \
  --file Dockerfile \
  .

if [ "$WITH_CUDA" -eq 1 ]; then
  echo "==> [2b/5] Building nothingup-cuda:cu128 in ACR (${ACR_NAME})..."
  az acr build \
    --registry "$ACR_NAME" \
    --image "nothingup-cuda:cu128" \
    --image "nothingup-cuda:${SHORT_SHA}" \
    --file Dockerfile.cuda \
    .
fi

echo "==> [3/5] Updating ${DASH_APP}, ${COORD_APP} and the sweep job to ${IMAGE_TAG}..."
az containerapp update \
  --name "$DASH_APP" \
  --resource-group "$RESOURCE_GROUP" \
  --image "$IMAGE_TAG" \
  --output none

# Voyages at sea are taken up again by the next coordinator (their berth leases lapse when this container exits, and
# `charter attach` re-attaches each ship), so a deploy is safe mid-voyage. Say how many there are, when this shell can
# read the database (THORP_PG and psql), so a person watching knows what to expect in the first minutes.
if [ -n "${THORP_PG:-}" ] && command -v psql >/dev/null 2>&1; then
  AT_SEA="$(psql "$THORP_PG" -Atc 'select count(*) from metasystem.s2_at_sea' 2>/dev/null || true)"
  if [ -n "$AT_SEA" ] && [ "$AT_SEA" != "0" ]; then
    echo "    ${AT_SEA} voyage(s) at sea: the new coordinator re-attaches each ship within a few minutes of starting."
  fi
fi

az containerapp update \
  --name "$COORD_APP" \
  --resource-group "$RESOURCE_GROUP" \
  --image "$IMAGE_TAG" \
  --output none

# The S3* sweep job runs the same image (infra/main.bicep: ${COORD_APP}-sweep); keep it on the release too.
if az containerapp job show --name "${COORD_APP}-sweep" --resource-group "$RESOURCE_GROUP" --output none 2>/dev/null; then
  az containerapp job update \
    --name "${COORD_APP}-sweep" \
    --resource-group "$RESOURCE_GROUP" \
    --image "$IMAGE_TAG" \
    --output none
else
  echo "    (no ${COORD_APP}-sweep job yet: deploy infra/main.bicep to create it)"
fi

wait_single_active_revision() {
  local app="$1"
  local max_wait="${2:-180}"
  local elapsed=0
  echo "==> Waiting for ${app} to converge to a single active revision (${SHORT_SHA})..."
  while [ "$elapsed" -lt "$max_wait" ]; do
    local summary
    summary="$(az containerapp revision list \
      --name "$app" \
      --resource-group "$RESOURCE_GROUP" \
      --query "[?properties.active].{name:name,image:properties.template.containers[0].image,state:properties.runningState,replicas:properties.replicas}" \
      --output tsv)"
    local count
    count="$(printf '%s\n' "$summary" | sed '/^$/d' | wc -l | tr -d ' ')"
    if [ "$count" -eq 1 ] && printf '%s\n' "$summary" | grep -q ":${SHORT_SHA}"; then
      echo "    ${app}: converged -> ${summary}"
      return 0
    fi
    sleep 5
    elapsed=$((elapsed + 5))
  done
  echo "WARNING: ${app} did not converge to single revision within ${max_wait}s:" >&2
  az containerapp revision list \
    --name "$app" \
    --resource-group "$RESOURCE_GROUP" \
    --query "[?properties.active].{name:name,image:properties.template.containers[0].image,state:properties.runningState,replicas:properties.replicas}" \
    --output table
  return 1
}

echo "==> [4/5] Verifying single-revision cutover..."
wait_single_active_revision "$DASH_APP" 180
wait_single_active_revision "$COORD_APP" 180

echo "==> [5/5] Coordinator revision & health summary:"
az containerapp revision list \
  --name "$COORD_APP" \
  --resource-group "$RESOURCE_GROUP" \
  --query "[0:3].{name:name,active:properties.active,state:properties.runningState,replicas:properties.replicas,created:properties.createdTime}" \
  --output table

echo "Done: deployed ${IMAGE_TAG} to ${DASH_APP} and ${COORD_APP}."
