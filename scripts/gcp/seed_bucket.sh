#!/usr/bin/env bash
# Upload the current local model packages and scores so the API and dashboard
# work before the first cloud pipeline run, plus the SEC profile cache so that
# run doesn't refetch ~10k company profiles. Raw data is not uploaded: the job
# downloads it directly from the SEC.
#   scripts/gcp/seed_bucket.sh <bucket-name>
set -euo pipefail

BUCKET="gs://${1:?usage: seed_bucket.sh <bucket-name>}"
cd "$(dirname "$0")/../.."

for dir in model model_credit scores monitoring; do
  gcloud storage rsync --recursive "artifacts/$dir" "$BUCKET/artifacts/$dir"
done
gcloud storage cp data/raw/sec/company_profiles.parquet "$BUCKET/data/raw/sec/"
echo "Seeded $BUCKET"
