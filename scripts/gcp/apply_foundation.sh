#!/usr/bin/env bash
# First apply, before any image exists: registry, data bucket, secret container
# and the GitHub deploy identity. Cloud Run needs an image to create a service,
# so the services and job come in the second, full `terraform apply`.
set -euo pipefail
cd "$(dirname "$0")/../../infra"

terraform apply \
  -target=google_artifact_registry_repository.images \
  -target=google_storage_bucket.data \
  -target=google_secret_manager_secret.sec_user_agent \
  -target=google_iam_workload_identity_pool_provider.github \
  -target=google_service_account_iam_member.deployer_wif \
  -target=google_artifact_registry_repository_iam_member.deployer_pushes \
  -target=google_project_iam_member.deployer_run \
  -target=google_service_account_iam_member.deployer_acts_as \
  "$@"
