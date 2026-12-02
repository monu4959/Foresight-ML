# Foresight-ML on Google Cloud

```
GitHub main ──CI passes──► Deploy workflow (keyless, Workload Identity)
                                │ docker build + push
                                ▼
                       Artifact Registry ──image──┬──────────────┬──────────────────┐
                                                  ▼              ▼                  ▼
                                    Cloud Run: foresight-api   foresight-dashboard   Cloud Run job:
                                    (scale to zero)            (scale to zero)       foresight-pipeline
                                                  │ read-only    │ read-only         │ read-write
                                                  └──────────────┴─── GCS bucket ────┘ 16 GiB, 4 vCPU
                                                        data/ + artifacts/              ▲
                                                                     Cloud Scheduler ────┘ monthly
```

| Piece | Choice | Why |
|---|---|---|
| API, dashboard | Cloud Run services, `min_instances = 0`, CPU only during requests | $0 when idle; a cold start of a few seconds is fine for a demo |
| Refresh + retrain | Cloud Run job running `foresight pipeline`, triggered by Cloud Scheduler | Managed Airflow (Composer) costs ~$300+/month; the DAGs stay in `orchestration/` for local use |
| Data | One bucket mounted with Cloud Storage FUSE | Same code paths as local; the job downloads SEC data itself |
| API features | `artifacts/scores/serving_features.parquet` (last 12 quarters) | 53 MB instead of the 258 MB history |
| Model promotion | Candidate package replaces the served one only if the quality gate passes | A bad retrain can't reach users |
| Secrets | Secret Manager; value added by `scripts/gcp/set_sec_secret.sh` | Never in code, Terraform state or logs |
| CI/CD auth | Workload Identity Federation, limited to `main` of this repo | No service-account keys (blocked by org policy anyway) |
| Cost guard | Budget alert at 50/90/100% of $10/month, credits excluded | Alerts reflect real spend even on the free trial |

Expected cost: roughly $1/month (pipeline run ≈ $0.40, storage ≈ $0.10, registry ≈ $0.10); serving
stays inside the Cloud Run free tier at demo traffic. MLflow stays local: in the job it writes to a
throwaway SQLite file, and each model manifest records its metrics, parameters and data fingerprint.

## First deployment

Prerequisites: Google Cloud CLI, Terraform ≥ 1.6, a project with billing.

```bash
gcloud auth login
gcloud auth application-default login          # credentials Terraform uses
PROJECT=foresight-ml

scripts/gcp/bootstrap.sh $PROJECT              # APIs + Terraform state bucket
cp infra/terraform.tfvars.example infra/terraform.tfvars   # fill in project + billing account
cd infra && terraform init -backend-config="bucket=$PROJECT-tfstate" && cd ..

scripts/gcp/apply_foundation.sh                # registry, bucket, secret, deploy identity
scripts/gcp/set_sec_secret.sh $PROJECT         # SEC User-Agent from .env (not printed)
scripts/gcp/seed_bucket.sh $PROJECT-foresight-data   # current models + scores (optional)
git push                                       # CI -> Deploy builds and pushes the image

cd infra && terraform apply                    # services, job, scheduler, budget
gcloud run jobs execute foresight-pipeline --region us-central1   # first cloud run
```

After that every push to `main` that passes CI is deployed automatically, and the job reruns on
the 3rd of each month. `terraform output` prints the URLs.

## Operating it

```bash
gcloud run jobs executions list --job foresight-pipeline --region us-central1
gcloud beta run jobs executions logs read <execution> --region us-central1
gcloud run services logs read foresight-api --region us-central1 --limit 50
```

The API and dashboard read the bucket at startup; after a pipeline run, new instances pick up the
new scores (idle instances scale to zero, so this happens on the next cold start).

## Tearing down

`terraform destroy` removes everything, including the data bucket. The state bucket from
`bootstrap.sh` is left in place; delete it with `gcloud storage rm -r gs://$PROJECT-tfstate`.
