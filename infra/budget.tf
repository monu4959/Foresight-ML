# Email the billing admins at 50/90/100% of the monthly budget. Credits are
# excluded so the alert reflects real usage even while the trial credit pays.
resource "google_billing_budget" "monthly" {
  billing_account = var.billing_account
  display_name    = "foresight-ml monthly"

  budget_filter {
    projects               = ["projects/${data.google_project.this.number}"]
    credit_types_treatment = "EXCLUDE_ALL_CREDITS"
  }

  amount {
    specified_amount {
      currency_code = "USD"
      units         = tostring(var.monthly_budget_usd)
    }
  }

  dynamic "threshold_rules" {
    for_each = [0.5, 0.9, 1.0]
    content {
      threshold_percent = threshold_rules.value
    }
  }

  depends_on = [google_project_service.apis]
}
