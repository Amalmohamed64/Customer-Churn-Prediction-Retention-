# Exploratory Data Analysis (EDA) Report — Customer Churn Prediction & Retention Intelligence Platform

**DEPI Track:** `Microsoft Azure Machine Learning`  
**Dataset:** IBM Telco Customer Churn (`7,043` customers, `21` raw columns)

---

## 1. Data Quality Audit & Cleaning Summary

| Check | Raw Finding | Cleaning Action Taken |
| :--- | :--- | :--- |
| **Dataset Dimensions** | `7,043` rows x `21` columns | Retained all `7,043` records; dropped `customerID` only inside modeling pipeline |
| **Duplicate IDs / Rows** | `0` duplicate IDs, `0` exact rows | Verified uniqueness; no deduplication drop needed |
| **Blank `TotalCharges`** | `11` whitespace strings (all at `tenure = 0`) | Cast to numeric and imputed `0.0` for newly onboarded 0-month customers |
| **Redundant Service Categories** | `"No internet service"` in 6 columns & `"No phone service"` in `MultipleLines` | Standardized to `"No"` (`InternetService == "No"` retains full signal) |
| **Type Standardization** | `SeniorCitizen` stored as `0/1`; `Churn` stored as `Yes/No` | Mapped `SeniorCitizen` to `No/Yes`; encoded target `Churn` as `0/1` |
| **Missing Values Post-Clean** | `0` nulls across all columns | Verified zero missing values before feature engineering |

---

## 2. Target Class Imbalance Analysis

- **Retained (`Churn = 0`):** `5,174` customers (`73.46%`)
- **Churned (`Churn = 1`):** `1,869` customers (`26.54%`)
- **Imbalance Ratio:** `2.77 : 1` (moderate class imbalance requiring `StratifiedKFold`, F1/Recall monitoring, and `SMOTE` / `class_weight='balanced'` evaluation).

![Target Class Imbalance](figures/01_target_class_imbalance.png)

---

## 3. Numerical Feature Profiles (Churned vs Retained)

| Feature | Overall Mean | Retained Median | Churned Median | Key Behavioral Insight |
| :--- | ---: | ---: | ---: | :--- |
| `tenure` (months) | 32.37 | 38.0 | 10.0 | Early-tenure customers (`<= 6` months) churn at **52.94%** vs **19.51%** for established users |
| `MonthlyCharges` ($) | 64.76 | 64.43 | 79.65 | Churned customers pay noticeably higher monthly bills |
| `TotalCharges` ($) | 2279.73 | 1679.53 | 703.55 | Lower cumulative spend among churners reflects shorter lifecycle tenure |

![Numerical Distributions](figures/02_numerical_distributions.png)

---

## 4. Key Categorical Cohort Churn Rates

| Segment | Highest-Risk Category | Churn Rate | Lowest-Risk Category | Churn Rate |
| :--- | :--- | ---: | :--- | ---: |
| `Contract` | Month-to-month | **42.71%** | Two year | 2.83% |
| `InternetService` | Fiber optic | **41.89%** | No | 7.40% |
| `PaymentMethod` | Electronic check | **45.29%** | Credit card (automatic) | 15.24% |
| `OnlineSecurity` | No | **31.33%** | Yes | 14.61% |
| `TechSupport` | No | **31.19%** | Yes | 15.17% |
| `SeniorCitizen` | Yes | **41.68%** | No | 23.61% |

- **Payment Commitment Insight:** Manual payment methods exhibit **34.67%** churn vs **15.98%** for automatic payments.

![Categorical Churn Rates](figures/03_categorical_churn_rates.png)

---

## 5. Correlation Analysis (Raw & Engineered Behavioral Features)

Top correlations with `Churn`:
- `tenure`: `-0.3522`
- `cost_per_service`: `+0.3129`
- `is_early_tenure`: `+0.3085`
- `is_autopay`: `-0.2099`
- `TotalCharges`: `-0.1983`
- `MonthlyCharges`: `+0.1934`
- `avg_monthly_spend`: `+0.1925`
- `protection_services`: `-0.1731`

![Correlation Heatmap](figures/04_correlation_heatmap.png)
