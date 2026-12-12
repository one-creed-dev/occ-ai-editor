#!/usr/bin/env bash
# =============================================================================
# OCC AI Video Editor — GCP Infrastructure Setup Script (Idempotent)
#
# Configures:
#   1. Required GCP APIs (Vertex AI, Cloud Storage, Cloud Run, Firestore)
#   2. Bucket lifecycle & protection rules across the 5 EU OCC buckets:
#        - gs://occ-proxies-and-intermediates : auto-delete after 30 days
#        - gs://occ-final-renders             : transition to NEARLINE after 90 days (no delete)
#        - gs://occ-brain-preferences         : NEVER delete; clears any lifecycle rules & enables versioning
#        - gs://occ-raw-footage               : verifies bucket exists (no destructive rules)
#        - gs://occ-song-and-catalog-manifests: enables versioning (no destructive rules)
#   3. Service account: occ-editor-runtime@<PROJECT_ID>.iam.gserviceaccount.com
#   4. Least-privilege IAM bindings:
#        - roles/storage.objectAdmin
#        - roles/aiplatform.user
#        - roles/datastore.user
#
# Usage:
#   ./scripts/setup_gcp.sh
#   GCP_PROJECT_ID=occ-ai-517417 PROXY_RETENTION_DAYS=30 ./scripts/setup_gcp.sh
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Load .env if present (without overriding explicitly exported env vars)
if [[ -f "${REPO_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/.env"
  set +a
fi

PROJECT_ID="${GCP_PROJECT_ID:-occ-ai-517417}"
SA_NAME="${OCC_SERVICE_ACCOUNT_NAME:-occ-editor-runtime}"
SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

BUCKET_RAW="${GCS_BUCKET_RAW_FOOTAGE:-occ-raw-footage}"
BUCKET_MANIFESTS="${GCS_BUCKET_MANIFESTS:-occ-song-and-catalog-manifests}"
BUCKET_PROXIES="${GCS_BUCKET_PROXIES:-occ-proxies-and-intermediates}"
BUCKET_FINALS="${GCS_BUCKET_FINAL_RENDERS:-occ-final-renders}"
BUCKET_BRAIN="${GCS_BUCKET_BRAIN:-occ-brain-preferences}"

PROXY_RETENTION_DAYS="${PROXY_RETENTION_DAYS:-30}"
FINAL_NEARLINE_DAYS="${FINAL_NEARLINE_DAYS:-90}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "==> Configuring OCC AI Editor GCP project: ${PROJECT_ID}"
gcloud config set project "${PROJECT_ID}" >/dev/null

# -----------------------------------------------------------------------------
# 1. Ensure Required APIs are Enabled
# -----------------------------------------------------------------------------
echo "==> Ensuring required GCP APIs are enabled..."
gcloud services enable \
  aiplatform.googleapis.com \
  storage.googleapis.com \
  run.googleapis.com \
  firestore.googleapis.com \
  iam.googleapis.com \
  --project="${PROJECT_ID}"

# -----------------------------------------------------------------------------
# 1b. Ensure EU Firestore Native Database Exists (Idempotent)
# -----------------------------------------------------------------------------
echo "==> Ensuring Firestore (default) Native database exists in eur3..."
if gcloud firestore databases describe --database="(default)" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  echo "    [ok] Firestore (default) database already exists."
else
  gcloud firestore databases create \
    --database="(default)" \
    --location=eur3 \
    --type=firestore-native \
    --project="${PROJECT_ID}"
  echo "    [created] Firestore (default) in eur3"
fi

# -----------------------------------------------------------------------------
# 2. Verify Existing EU Buckets
# -----------------------------------------------------------------------------
echo "==> Verifying OCC GCS buckets exist..."
for BUCKET in "${BUCKET_RAW}" "${BUCKET_MANIFESTS}" "${BUCKET_PROXIES}" "${BUCKET_FINALS}" "${BUCKET_BRAIN}"; do
  if ! gcloud storage buckets describe "gs://${BUCKET}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
    echo "ERROR: Expected bucket gs://${BUCKET} not found in project ${PROJECT_ID}." >&2
    exit 1
  fi
  echo "    [ok] gs://${BUCKET}"
done

# -----------------------------------------------------------------------------
# 3. Bucket Lifecycle & Protection Rules
# -----------------------------------------------------------------------------
echo "==> Applying lifecycle rule to gs://${BUCKET_PROXIES} (auto-delete after ${PROXY_RETENTION_DAYS} days)..."
cat > "${TMP_DIR}/proxies_lifecycle.json" <<EOF
{
  "rule": [
    {
      "action": { "type": "Delete" },
      "condition": { "age": ${PROXY_RETENTION_DAYS} }
    }
  ]
}
EOF
gcloud storage buckets update "gs://${BUCKET_PROXIES}" \
  --lifecycle-file="${TMP_DIR}/proxies_lifecycle.json" \
  --project="${PROJECT_ID}"

echo "==> Applying retention/cost lifecycle rule to gs://${BUCKET_FINALS} (Nearline after ${FINAL_NEARLINE_DAYS} days, no delete)..."
cat > "${TMP_DIR}/finals_lifecycle.json" <<EOF
{
  "rule": [
    {
      "action": {
        "type": "SetStorageClass",
        "storageClass": "NEARLINE"
      },
      "condition": {
        "age": ${FINAL_NEARLINE_DAYS},
        "matchesStorageClass": ["STANDARD"]
      }
    }
  ]
}
EOF
gcloud storage buckets update "gs://${BUCKET_FINALS}" \
  --lifecycle-file="${TMP_DIR}/finals_lifecycle.json" \
  --versioning \
  --project="${PROJECT_ID}"

echo "==> Hardening gs://${BUCKET_BRAIN} (NEVER delete: clearing lifecycle rules + enabling object versioning)..."
gcloud storage buckets update "gs://${BUCKET_BRAIN}" \
  --clear-lifecycle \
  --versioning \
  --project="${PROJECT_ID}"

echo "==> Enabling versioning on gs://${BUCKET_MANIFESTS} (protects song & catalog manifests)..."
gcloud storage buckets update "gs://${BUCKET_MANIFESTS}" \
  --versioning \
  --project="${PROJECT_ID}"

# -----------------------------------------------------------------------------
# 4. Create Service Account (Idempotent)
# -----------------------------------------------------------------------------
echo "==> Ensuring service account ${SA_EMAIL} exists..."
if gcloud iam service-accounts describe "${SA_EMAIL}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  echo "    [ok] Service account ${SA_EMAIL} already exists."
else
  gcloud iam service-accounts create "${SA_NAME}" \
    --display-name="OCC AI Editor Runtime" \
    --description="Least-privilege runtime identity for OCC AI Video Editor pipeline and Cloud Run" \
    --project="${PROJECT_ID}"
  echo "    [created] ${SA_EMAIL}"
fi

# -----------------------------------------------------------------------------
# 5. Least-Privilege IAM Role Bindings (with IAM propagation retry)
# -----------------------------------------------------------------------------
echo "==> Binding least-privilege IAM roles to ${SA_EMAIL}..."
ROLES=(
  "roles/storage.objectAdmin"
  "roles/aiplatform.user"
  "roles/datastore.user"
)

for ROLE in "${ROLES[@]}"; do
  ATTEMPT=1
  MAX_ATTEMPTS=6
  while true; do
    if gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
      --member="serviceAccount:${SA_EMAIL}" \
      --role="${ROLE}" \
      --condition=None \
      --quiet >/dev/null 2>&1; then
      echo "    [bound] ${ROLE}"
      break
    fi
    if [[ "${ATTEMPT}" -ge "${MAX_ATTEMPTS}" ]]; then
      echo "ERROR: Failed to bind ${ROLE} to ${SA_EMAIL} after ${MAX_ATTEMPTS} attempts." >&2
      gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
        --member="serviceAccount:${SA_EMAIL}" \
        --role="${ROLE}" \
        --condition=None \
        --quiet
      exit 1
    fi
    echo "    [wait] Waiting for IAM propagation of ${SA_EMAIL} (attempt ${ATTEMPT}/${MAX_ATTEMPTS})..."
    sleep 4
    ATTEMPT=$((ATTEMPT + 1))
  done
done

# -----------------------------------------------------------------------------
# 6. Summary
# -----------------------------------------------------------------------------
echo ""
echo "============================================================================="
echo "OCC AI Editor GCP setup complete for project: ${PROJECT_ID}"
echo "  Service Account : ${SA_EMAIL}"
echo "  IAM Roles       : roles/storage.objectAdmin, roles/aiplatform.user, roles/datastore.user"
echo "  Lifecycle Rules :"
echo "    - gs://${BUCKET_PROXIES}   -> Delete after ${PROXY_RETENTION_DAYS} days"
echo "    - gs://${BUCKET_FINALS}    -> Nearline after ${FINAL_NEARLINE_DAYS} days + versioning"
echo "    - gs://${BUCKET_MANIFESTS} -> Versioning enabled (no delete)"
echo "    - gs://${BUCKET_BRAIN}     -> Versioning enabled, NO delete lifecycle rule"
echo ""
echo "Next steps for local development (preferred: keyless ADC):"
echo "  gcloud auth application-default login --project=${PROJECT_ID}"
echo "  gcloud auth application-default set-quota-project ${PROJECT_ID}"
echo "  cp .env.example .env"
echo "============================================================================="
