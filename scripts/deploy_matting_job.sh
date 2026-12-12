#!/usr/bin/env bash
# Ready-to-deploy Google Cloud Run Job (L4 GPU) for heavy 4K RVM matting batches.
# Costs $0 when not executing — run this script only when you want to enable cloud GPU offload.
set -euo pipefail

PROJECT_ID="${GCP_PROJECT_ID:-occ-ai-517417}"
REGION="${CLOUD_RUN_GPU_REGION:-europe-west4}"
REPO="occ-editor"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/occ-matting-gpu:v2"
JOB_NAME="occ-matting-worker"
SA_EMAIL="occ-editor-runtime@${PROJECT_ID}.iam.gserviceaccount.com"

echo "==> Ensuring Artifact Registry repo '${REPO}' exists in ${REGION}..."
gcloud artifacts repositories describe "${REPO}" \
  --project="${PROJECT_ID}" --location="${REGION}" >/dev/null 2>&1 || \
gcloud artifacts repositories create "${REPO}" \
  --project="${PROJECT_ID}" \
  --location="${REGION}" \
  --repository-format=docker \
  --description="OCC AI Video Editor GPU worker images"

echo "==> Building GPU matting container via Cloud Build..."
gcloud builds submit \
  --project="${PROJECT_ID}" \
  --config=<(cat <<EOF
steps:
- name: 'gcr.io/cloud-builders/docker'
  args: ['build', '-f', 'Dockerfile.gpu', '-t', '${IMAGE}', '.']
images: ['${IMAGE}']
EOF
) .

echo "==> Deploying Cloud Run Job '${JOB_NAME}' (1x NVIDIA L4 GPU, 16Gi RAM, zero idle cost)..."
gcloud run jobs deploy "${JOB_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --image="${IMAGE}" \
  --service-account="${SA_EMAIL}" \
  --cpu=4 \
  --memory=16Gi \
  --gpu=1 \
  --gpu-type=nvidia-l4 \
  --max-retries=1 \
  --task-timeout=3600 \
  --set-env-vars="GCP_PROJECT_ID=${PROJECT_ID},OCC_STORAGE_MODE=gcs"

echo "==> Done! Execute a cloud GPU matte job anytime with:"
echo "    gcloud run jobs execute ${JOB_NAME} --region=${REGION} --args='--input-uri,gs://...,--matte-key,...,--height,1920'"
