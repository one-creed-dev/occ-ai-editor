#!/usr/bin/env bash
# Launch both the OCC AI Editor FastAPI backend (:8000) and Next.js Dashboard (:3000).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

trap 'kill 0' EXIT

echo "==> Starting OCC API on http://localhost:8000 ..."
(cd "${REPO_ROOT}" && .venv/bin/uvicorn pipeline.api:app --host 127.0.0.1 --port 8000) &

echo "==> Starting OCC Studio Dashboard on http://localhost:3000 ..."
(cd "${REPO_ROOT}/dashboard" && npm run start) &

wait
