#!/usr/bin/env bash
# One-time setup before the first `terraform init`: the APIs Terraform itself
# needs and a versioned bucket for Terraform state.
#   scripts/gcp/bootstrap.sh <project-id> [region]
set -euo pipefail

PROJECT_ID="${1:?usage: bootstrap.sh <project-id> [region]}"
REGION="${2:-us-central1}"
BUCKET="gs://${PROJECT_ID}-tfstate"

gcloud services enable --project "$PROJECT_ID" \
  serviceusage.googleapis.com cloudresourcemanager.googleapis.com \
  storage.googleapis.com iam.googleapis.com cloudbilling.googleapis.com

if ! gcloud storage buckets describe "$BUCKET" --project "$PROJECT_ID" >/dev/null 2>&1; then
  gcloud storage buckets create "$BUCKET" --project "$PROJECT_ID" --location "$REGION" \
    --uniform-bucket-level-access --public-access-prevention
fi
gcloud storage buckets update "$BUCKET" --versioning

echo "State bucket ready: $BUCKET"
echo "Next: cd infra && terraform init -backend-config=\"bucket=${PROJECT_ID}-tfstate\""
