#!/usr/bin/env bash
set -euo pipefail

# Build the shared slim CPU worker image & deploy BOTH `occ-catalog-worker` and `occ-creative-edit-worker`
# in `europe-west2` (London — right next to `gs://occ-raw-footage` for $0 egress and 0% laptop CPU!).

GCP_ACCOUNT="${GCP_ACCOUNT:-96apowell@gmail.com}"
GCP_PROJECT_ID="${GCP_PROJECT_ID:-occ-ai-517417}"
GCP_REGION="${GCP_REGION:-europe-west2}"
AR_REPO="${AR_REPO:-occ-containers}"
IMAGE_URI="${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT_ID}/${AR_REPO}/occ-catalog-worker:latest"

echo "==> Building shared slim CPU worker image via Cloud Build in ${GCP_REGION}: ${IMAGE_URI}"
gcloud builds submit \
  --account="${GCP_ACCOUNT}" \
  --project="${GCP_PROJECT_ID}" \
  --region="${GCP_REGION}" \
  --config=cloudrun/cloudbuild.catalog.yaml \
  --substitutions="_IMAGE_URI=${IMAGE_URI}" \
  .

echo "==> Deploying Cloud Run Job 'occ-creative-edit-worker' in ${GCP_REGION}..."
gcloud run jobs replace cloudrun/creative-edit-worker.yaml \
  --account="${GCP_ACCOUNT}" \
  --project="${GCP_PROJECT_ID}" \
  --region="${GCP_REGION}"

echo "==> Done! Execute a cloud creative edit render:"
echo "gcloud run jobs execute occ-creative-edit-worker --account=${GCP_ACCOUNT} --project=${GCP_PROJECT_ID} --region=${GCP_REGION} --wait --update-env-vars=OCC_EDIT_PROJECT_ID=little_history_reel_3,OCC_EDIT_PLAN_ID=<plan_id>"
