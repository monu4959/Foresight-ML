variable "project_id" {
  description = "GCP project that hosts everything."
  type        = string
}

variable "region" {
  description = "Region for Cloud Run, Artifact Registry, the bucket and the scheduler."
  type        = string
  default     = "us-central1"
}

variable "billing_account" {
  description = "Billing account ID (XXXXXX-XXXXXX-XXXXXX) for the budget alert."
  type        = string
}

variable "monthly_budget_usd" {
  description = "Alert at 50/90/100% of this monthly spend (before trial credits)."
  type        = number
  default     = 10
}

variable "github_repository" {
  description = "owner/name of the repo whose main branch may deploy via Workload Identity."
  type        = string
  default     = "monu4959/Foresight-ML"
}

variable "image_tag" {
  description = "Image tag used when a service or job is first created; CI rolls out later tags."
  type        = string
  default     = "latest"
}

variable "pipeline_schedule" {
  description = "Cron (UTC) for the refresh + retrain job. Default: 06:00 on the 3rd of each month."
  type        = string
  default     = "0 6 3 * *"
}

variable "pipeline_trials" {
  description = "Optuna trials per model in the scheduled retrain."
  type        = number
  default     = 25
}

variable "public" {
  description = "Allow unauthenticated access to the API and dashboard."
  type        = bool
  default     = true
}
