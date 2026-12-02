terraform {
  required_version = ">= 1.6"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 7.0"
    }
  }

  # State lives in a bucket created by scripts/gcp/bootstrap.sh:
  #   terraform init -backend-config="bucket=<project-id>-tfstate"
  backend "gcs" {
    prefix = "foresight-ml"
  }
}

provider "google" {
  project = var.project_id
  region  = var.region

  # budgets and a few other APIs need a quota project when called with user credentials
  user_project_override = true
  billing_project       = var.project_id
}

data "google_project" "this" {}
