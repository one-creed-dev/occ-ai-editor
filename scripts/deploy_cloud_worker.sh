#!/usr/bin/env bash
set -euo pipefail

# Build & deploy the OCC AI Editor Cloud Run GPU Worker (NVIDIA L4 in europe-west4).
# Usage:
#   ./scripts/deploy_cloud_worker.sh
# Optional env overrides: GCP_PROJECT_ID, GCP_GPU_REGION, AR_REPO

GCP_PROJECT_ID="${GCP_PROJECT_ID:-occ-ai-517417}"
GCP_GPU_REGION="${GCP_GPU_REGION:-europe-west4}"
AR_REPO="${AR_REPO:-occ-containers}"
IMAGE_URI="${GCP_GPU_REGION}-docker.pkg.dev/${GCP_PROJECT_ID}/${AR_REPO}/occ-ai-gpu-worker:latest"

echo "==> Ensuring Artifact Registry repo '${AR_REPO}' exists in ${GCP_GPU_REGION}..."
gcloud artifacts repositories describe "${AR_REPO}" \
  --project="${GCP_PROJECT_ID}" \
  --location="${GCP_GPU_REGION}" >/dev/null 2>&1 || \
gcloud artifacts repositories create "${AR_REPO}" \
  --project="${GCP_PROJECT_ID}" \
  --location="${GCP_GPU_REGION}" \
  --repository-format=docker \
  --description="OCC AI Editor GPU render worker images"

echo "==> Building GPU worker image via Cloud Build: ${IMAGE_URI}"
gcloud builds submit \
  --project="${GCP_PROJECT_ID}" \
  --region="${GCP_GPU_REGION}" \
  --tag="${IMAGE_URI}" \
  --dockerfile=Dockerfile.gpu-worker \
  .

echo "==> Deploying Cloud Run GPU Job (occ-ai-gpu-worker) in ${GCP_GPU_REGION}..."
gcloud run jobs replace cloudrun/worker.yaml \
  --project="${GCP_PROJECT_ID}" \
  --region="${GCP_GPU_REGION}"

echo "==> Done! To execute a remote render job:"
echo "gcloud run jobs execute occ-ai-gpu-worker --project=${GCP_PROJECT_ID} --region=${GCP_GPU_REGION} \\"
echo "  --update-env-vars=OCC_JOB_PROJECT_ID=little_history_reel_3,OCC_JOB_SET_ID=blender_parisian_tunnel,OCC_JOB_COLOR_PRESET=french_nocturne_35mm"
