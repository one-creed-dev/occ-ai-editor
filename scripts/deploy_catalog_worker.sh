#!/usr/bin/env bash
set -euo pipefail

# Build & deploy the OCC Catalog Manager Cloud Run Job (`occ-catalog-worker`) in `europe-west2` (London)
# Right next to `gs://occ-raw-footage` for $0 egress and 0% local laptop CPU.
# Usage:
#   ./scripts/deploy_catalog_worker.sh

GCP_ACCOUNT="${GCP_ACCOUNT:-96apowell@gmail.com}"
GCP_PROJECT_ID="${GCP_PROJECT_ID:-occ-ai-517417}"
GCP_REGION="${GCP_REGION:-europe-west2}"
AR_REPO="${AR_REPO:-occ-containers}"
IMAGE_URI="${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT_ID}/${AR_REPO}/occ-catalog-worker:latest"

echo "==> Ensuring Artifact Registry repo '${AR_REPO}' exists in ${GCP_REGION}..."
gcloud artifacts repositories describe "${AR_REPO}" \
  --account="${GCP_ACCOUNT}" \
  --project="${GCP_PROJECT_ID}" \
  --location="${GCP_REGION}" >/dev/null 2>&1 || \
gcloud artifacts repositories create "${AR_REPO}" \
  --account="${GCP_ACCOUNT}" \
  --project="${GCP_PROJECT_ID}" \
  --location="${GCP_REGION}" \
  --repository-format=docker \
  --description="OCC AI Editor worker images (London / zero-egress to occ-raw-footage)"

echo "==> Building slim CPU catalog worker image via Cloud Build in ${GCP_REGION}: ${IMAGE_URI}"
gcloud builds submit \
  --account="${GCP_ACCOUNT}" \
  --project="${GCP_PROJECT_ID}" \
  --region="${GCP_REGION}" \
  --config=cloudrun/cloudbuild.catalog.yaml \
  --substitutions="_IMAGE_URI=${IMAGE_URI}" \
  .

echo "==> Deploying Cloud Run Job 'occ-catalog-worker' in ${GCP_REGION}..."
gcloud run jobs replace cloudrun/catalog-worker.yaml \
  --account="${GCP_ACCOUNT}" \
  --project="${GCP_PROJECT_ID}" \
  --region="${GCP_REGION}"

echo "==> Done! Execute 20-clip pilot:"
echo "gcloud run jobs execute occ-catalog-worker --account=${GCP_ACCOUNT} --project=${GCP_PROJECT_ID} --region=${GCP_REGION} --wait"
echo "==> Or fan out full archive across 8 parallel cloud tasks:"
echo "gcloud run jobs execute occ-catalog-worker --account=${GCP_ACCOUNT} --project=${GCP_PROJECT_ID} --region=${GCP_REGION} --tasks=8 --update-env-vars=OCC_CATALOG_LIMIT=0,OCC_CATALOG_STRATIFIED=false"
