# Foundations: APIs, image registry, data bucket, secret, service accounts.

locals {
  services = [
    "artifactregistry.googleapis.com",
    "billingbudgets.googleapis.com",
    "cloudbuild.googleapis.com",
    "cloudresourcemanager.googleapis.com",
    "cloudscheduler.googleapis.com",
    "iam.googleapis.com",
    "iamcredentials.googleapis.com",
    "run.googleapis.com",
    "secretmanager.googleapis.com",
    "storage.googleapis.com",
    "sts.googleapis.com",
  ]
  image_base = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.images.repository_id}/foresight-ml"
  image      = "${local.image_base}:${var.image_tag}"
}

resource "google_project_service" "apis" {
  for_each           = toset(local.services)
  service            = each.value
  disable_on_destroy = false
}

# ---------------------------------------------------------------- images
resource "google_artifact_registry_repository" "images" {
  repository_id = "foresight"
  location      = var.region
  format        = "DOCKER"
  description   = "Foresight-ML container images"

  cleanup_policy_dry_run = false
  cleanup_policies {
    id     = "keep-recent"
    action = "KEEP"
    most_recent_versions {
      keep_count = 5
    }
  }
  cleanup_policies {
    id     = "delete-old"
    action = "DELETE"
    condition {
      older_than = "2592000s" # 30 days; the five newest are always kept
    }
  }

  depends_on = [google_project_service.apis]
}

# ---------------------------------------------------------------- data
# Raw downloads, processed panels, model packages and scores. The pipeline job
# mounts it read-write; the API and dashboard mount it read-only.
resource "google_storage_bucket" "data" {
  name                        = "${var.project_id}-foresight-data"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = true

  soft_delete_policy {
    retention_duration_seconds = 0 # raw zips are re-downloadable; don't pay to keep deleted copies
  }

  depends_on = [google_project_service.apis]
}

# ---------------------------------------------------------------- secret
# Only the container is declared here. The value (SEC User-Agent with a contact
# email) is added out of band so it never lands in Terraform state:
#   scripts/gcp/set_sec_secret.sh
resource "google_secret_manager_secret" "sec_user_agent" {
  secret_id = "sec-user-agent"
  replication {
    auto {}
  }
  depends_on = [google_project_service.apis]
}

# ---------------------------------------------------------------- identities
resource "google_service_account" "serve" {
  account_id   = "foresight-serve"
  display_name = "Foresight API and dashboard (read-only data)"
  depends_on   = [google_project_service.apis]
}

resource "google_service_account" "pipeline" {
  account_id   = "foresight-pipeline"
  display_name = "Foresight refresh + retrain job"
  depends_on   = [google_project_service.apis]
}

resource "google_service_account" "scheduler" {
  account_id   = "foresight-scheduler"
  display_name = "Cloud Scheduler trigger for the pipeline job"
  depends_on   = [google_project_service.apis]
}

resource "google_storage_bucket_iam_member" "serve_reads" {
  bucket = google_storage_bucket.data.name
  role   = "roles/storage.objectViewer"
  member = google_service_account.serve.member
}

resource "google_storage_bucket_iam_member" "pipeline_writes" {
  bucket = google_storage_bucket.data.name
  role   = "roles/storage.objectUser"
  member = google_service_account.pipeline.member
}

resource "google_secret_manager_secret_iam_member" "pipeline_reads_secret" {
  secret_id = google_secret_manager_secret.sec_user_agent.id
  role      = "roles/secretmanager.secretAccessor"
  member    = google_service_account.pipeline.member
}
