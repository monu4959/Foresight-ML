output "api_url" {
  value = google_cloud_run_v2_service.api.uri
}

output "dashboard_url" {
  value = google_cloud_run_v2_service.dashboard.uri
}

output "image" {
  description = "Push images here (any tag); CI deploys by digest."
  value       = local.image_base
}

output "data_bucket" {
  value = google_storage_bucket.data.name
}

output "pipeline_job" {
  value = google_cloud_run_v2_job.pipeline.name
}

output "github_workload_identity_provider" {
  description = "For google-github-actions/auth in the deploy workflow."
  value       = google_iam_workload_identity_pool_provider.github.name
}

output "github_deployer_service_account" {
  value = google_service_account.deployer.email
}
