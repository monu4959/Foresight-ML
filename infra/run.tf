# Cloud Run: API + dashboard (scale to zero) and the scheduled pipeline job.

locals {
  mount_path = "/mnt/store"
  app_env = {
    DATA_DIR      = "${local.mount_path}/data"
    ARTIFACTS_DIR = "${local.mount_path}/artifacts"
  }
}

# ---------------------------------------------------------------- API
resource "google_cloud_run_v2_service" "api" {
  name                = "foresight-api"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false

  template {
    service_account       = google_service_account.serve.email
    execution_environment = "EXECUTION_ENVIRONMENT_GEN2"
    timeout               = "60s"

    scaling {
      min_instance_count = 0
      max_instance_count = 2
    }

    containers {
      image   = local.image
      command = ["foresight", "serve", "--host", "0.0.0.0", "--port", "8000"]

      ports {
        container_port = 8000
      }
      resources {
        limits            = { cpu = "1", memory = "2Gi" }
        cpu_idle          = true # billed only while handling requests
        startup_cpu_boost = true
      }
      dynamic "env" {
        for_each = local.app_env
        content {
          name  = env.key
          value = env.value
        }
      }
      startup_probe {
        http_get {
          path = "/health"
        }
        period_seconds    = 5
        failure_threshold = 24 # model + snapshot load from the bucket
      }
      volume_mounts {
        name       = "store"
        mount_path = local.mount_path
      }
    }

    volumes {
      name = "store"
      gcs {
        bucket        = google_storage_bucket.data.name
        read_only     = true
        mount_options = ["implicit-dirs"]
      }
    }
  }

  lifecycle {
    # CI rolls out new images; Terraform owns everything else
    ignore_changes = [template[0].containers[0].image, client, client_version]
  }

  depends_on = [google_storage_bucket_iam_member.serve_reads]
}

# ---------------------------------------------------------------- dashboard
resource "google_cloud_run_v2_service" "dashboard" {
  name                = "foresight-dashboard"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false

  template {
    service_account                  = google_service_account.serve.email
    execution_environment            = "EXECUTION_ENVIRONMENT_GEN2"
    session_affinity                 = true # Streamlit keeps a websocket per session
    timeout                          = "3600s"
    max_instance_request_concurrency = 40

    scaling {
      min_instance_count = 0
      max_instance_count = 2
    }

    containers {
      image = local.image
      command = [
        "streamlit", "run", "src/foresight/dashboard/app.py",
        "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true",
        "--browser.gatherUsageStats=false",
      ]

      ports {
        container_port = 8501
      }
      resources {
        limits            = { cpu = "1", memory = "1Gi" }
        cpu_idle          = true
        startup_cpu_boost = true
      }
      dynamic "env" {
        for_each = local.app_env
        content {
          name  = env.key
          value = env.value
        }
      }
      volume_mounts {
        name       = "store"
        mount_path = local.mount_path
      }
    }

    volumes {
      name = "store"
      gcs {
        bucket        = google_storage_bucket.data.name
        read_only     = true
        mount_options = ["implicit-dirs"]
      }
    }
  }

  lifecycle {
    ignore_changes = [template[0].containers[0].image, client, client_version]
  }

  depends_on = [google_storage_bucket_iam_member.serve_reads]
}

resource "google_cloud_run_v2_service_iam_member" "public" {
  for_each = var.public ? {
    api       = google_cloud_run_v2_service.api.name
    dashboard = google_cloud_run_v2_service.dashboard.name
  } : {}
  location = var.region
  name     = each.value
  role     = "roles/run.invoker"
  member   = "allUsers"
}

# ---------------------------------------------------------------- pipeline job
# Fresh SEC downloads -> panel -> labels -> features -> both models -> scores -> drift.
# A model that fails its quality gate is not promoted; the job then ends non-zero.
resource "google_cloud_run_v2_job" "pipeline" {
  name                = "foresight-pipeline"
  location            = var.region
  deletion_protection = false

  template {
    task_count = 1

    template {
      service_account       = google_service_account.pipeline.email
      execution_environment = "EXECUTION_ENVIRONMENT_GEN2"
      timeout               = "10800s"
      max_retries           = 0 # a rerun repeats every download; retry by hand instead

      containers {
        image   = local.image
        command = ["foresight", "pipeline", "--trials", tostring(var.pipeline_trials)]

        resources {
          limits = { cpu = "4", memory = "16Gi" }
        }
        dynamic "env" {
          for_each = merge(local.app_env, {
            # SQLite does not belong on a FUSE mount; run history is kept in the
            # model manifests and in local MLflow runs
            MLFLOW_TRACKING_URI = "sqlite:////tmp/mlflow.db"
          })
          content {
            name  = env.key
            value = env.value
          }
        }
        env {
          name = "SEC_USER_AGENT"
          value_source {
            secret_key_ref {
              secret  = google_secret_manager_secret.sec_user_agent.secret_id
              version = "latest"
            }
          }
        }
        volume_mounts {
          name       = "store"
          mount_path = local.mount_path
        }
      }

      volumes {
        name = "store"
        gcs {
          bucket        = google_storage_bucket.data.name
          read_only     = false
          mount_options = ["implicit-dirs"]
        }
      }
    }
  }

  lifecycle {
    ignore_changes = [template[0].template[0].containers[0].image, client, client_version]
  }

  depends_on = [
    google_storage_bucket_iam_member.pipeline_writes,
    google_secret_manager_secret_iam_member.pipeline_reads_secret,
  ]
}

resource "google_cloud_run_v2_job_iam_member" "scheduler_runs_pipeline" {
  location = var.region
  name     = google_cloud_run_v2_job.pipeline.name
  role     = "roles/run.invoker"
  member   = google_service_account.scheduler.member
}

resource "google_cloud_scheduler_job" "pipeline" {
  name        = "foresight-pipeline-monthly"
  region      = var.region
  schedule    = var.pipeline_schedule
  time_zone   = "Etc/UTC"
  description = "Refresh SEC data and retrain both Foresight-ML models"

  http_target {
    http_method = "POST"
    uri         = "https://run.googleapis.com/v2/${google_cloud_run_v2_job.pipeline.id}:run"
    oauth_token {
      service_account_email = google_service_account.scheduler.email
    }
  }

  retry_config {
    retry_count = 0
  }

  depends_on = [google_cloud_run_v2_job_iam_member.scheduler_runs_pipeline]
}
