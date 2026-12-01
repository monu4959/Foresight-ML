# Data bias & stability report

Rows analysed: 142,116. Overall positive rate: 3.10%.

## Label base rate and missingness by slice

| slice | value | rows | positive_rate | rate_ratio_vs_overall | missing_revenue | missing_operating_cash_flow | missing_interest_expense | missing_current_assets |
|---|---|---|---|---|---|---|---|---|
| sector | Agriculture | 311 | 0.0064 | 0.21 | 0.331 | 0.135 | 0.383 | 0.0 |
| sector | Construction | 2067 | 0.0082 | 0.27 | 0.168 | 0.08 | 0.349 | 0.476 |
| sector | Finance, Insurance & Real Estate | 48250 | 0.0126 | 0.41 | 0.455 | 0.107 | 0.112 | 0.924 |
| sector | Manufacturing | 38048 | 0.0416 | 1.34 | 0.104 | 0.101 | 0.279 | 0.016 |
| sector | Mining | 6483 | 0.0528 | 1.7 | 0.148 | 0.131 | 0.238 | 0.005 |
| sector | Retail Trade | 7629 | 0.0248 | 0.8 | 0.091 | 0.134 | 0.396 | 0.008 |
| sector | Services | 18609 | 0.0587 | 1.89 | 0.078 | 0.104 | 0.261 | 0.059 |
| sector | Transportation & Utilities | 16036 | 0.0324 | 1.05 | 0.132 | 0.114 | 0.227 | 0.01 |
| sector | Unknown | 1122 | 0.0009 | 0.03 | 0.936 | 0.016 | 0.217 | 0.973 |
| sector | Wholesale Trade | 3561 | 0.0154 | 0.5 | 0.064 | 0.125 | 0.289 | 0.018 |
| size_bucket | $1-5B | 75768 | 0.0443 | 1.43 | 0.25 | 0.115 | 0.234 | 0.32 |
| size_bucket | $20B+ | 25162 | 0.0085 | 0.27 | 0.187 | 0.094 | 0.214 | 0.421 |
| size_bucket | $5-20B | 41186 | 0.0204 | 0.66 | 0.224 | 0.104 | 0.196 | 0.336 |
| era | 2010-2019 | 82740 | 0.0222 | 0.72 | 0.254 | 0.174 | 0.204 | 0.34 |
| era | 2020+ | 59376 | 0.0433 | 1.4 | 0.199 | 0.015 | 0.24 | 0.346 |

## Feature drift: training period vs. later period (PSI)

Firm-level features: 15 at PSI >= 0.25 (alert), 18 at >= 0.1 (warn), 122 total.

| feature | kind | psi | status |
|---|---|---|---|
| pretax_income | firm | 0.65 | alert |
| ocf_to_assets_chg_4q | firm | 0.61 | alert |
| financing_cash_flow | firm | 0.585 | alert |
| quarters_since_first | firm | 0.58 | alert |
| ocf_to_assets_mean_8q | firm | 0.501 | alert |
| operating_cash_flow | firm | 0.481 | alert |
| slog_operating_cash_flow | firm | 0.481 | alert |
| ocf_to_assets_mean_4q | firm | 0.48 | alert |
| ocf_to_assets | firm | 0.477 | alert |
| ocf_to_assets_chg_1q | firm | 0.473 | alert |
| ocf_to_assets_std_8q | firm | 0.468 | alert |
| accruals_to_assets | firm | 0.463 | alert |
| ocf_to_assets_std_4q | firm | 0.432 | alert |
| ocf_to_liabilities | firm | 0.379 | alert |
| investing_cash_flow | firm | 0.301 | alert |

Macro features take one value per quarter, so their PSI measures a change of
economic regime rather than data quality (e.g. the 2022-23 inflation and rate
shock lies outside the 2010-19 training range).

| feature | kind | psi | status |
|---|---|---|---|
| gdp_growth_yoy | macro | 8.115 | alert |
| inflation_yoy | macro | 7.839 | alert |
| unemployment | macro | 7.17 | alert |
| term_spread | macro | 6.086 | alert |
| credit_spread | macro | 5.91 | alert |
| fed_funds_chg_4q | macro | 5.888 | alert |
| unemployment_chg_4q | macro | 4.814 | alert |
| fed_funds | macro | 4.74 | alert |
| credit_spread_chg_4q | macro | 4.722 | alert |
| vix | macro | 4.674 | alert |
| fed_funds_x_leverage | macro | 1.769 | alert |
| credit_spread_x_leverage | macro | 0.579 | alert |
| unemployment_x_margin | macro | 0.077 | ok |
