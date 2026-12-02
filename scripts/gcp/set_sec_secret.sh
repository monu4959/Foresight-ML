#!/usr/bin/env bash
# Copy SEC_USER_AGENT from the local .env into Secret Manager without printing it.
#   scripts/gcp/set_sec_secret.sh <project-id>
set -euo pipefail

PROJECT_ID="${1:?usage: set_sec_secret.sh <project-id>}"
ENV_FILE="$(dirname "$0")/../../.env"

value=$(sed -n 's/^SEC_USER_AGENT=//p' "$ENV_FILE" | tail -n1 | tr -d '"\r')
if [[ -z "$value" ]]; then
  echo "SEC_USER_AGENT not found in $ENV_FILE" >&2
  exit 1
fi
printf '%s' "$value" | gcloud secrets versions add sec-user-agent \
  --project "$PROJECT_ID" --data-file=- >/dev/null
echo "Added a new version of secret sec-user-agent (value not shown)."
