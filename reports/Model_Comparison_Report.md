# Model Comparison & Retention Intelligence Report — Customer Churn Prediction & Retention Intelligence Platform

**DEPI Track:** `Microsoft Azure Machine Learning`  
**Champion Model:** `Decision Tree` (`F1 = 0.6348`, `Recall = 0.7995`, `Precision = 0.5264`, `Accuracy = 0.7559`, `ROC-AUC = 0.8346`)  
**Total Tracked MLflow Runs:** `26` (stored in `mlflow.db` and exported to [mlflow_experiment_history.csv](mlflow_experiment_history.csv))

---

## 1. Tuned 5-Model Comparison (Held-Out Test Set, N = 1,409)

| Model | Precision | Recall | F1-Score | Accuracy | ROC-AUC | Train F1 | Overfit Gap (Train-Test) | 5-Fold CV F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Decision Tree** **(Champion)** | 0.5264 | 0.7995 | **0.6348** | 0.7559 | 0.8346 | 0.6522 | +0.0173 | 0.6212 +/- 0.0166 |
| **SVM** | 0.5341 | 0.7754 | **0.6325** | 0.7608 | 0.8331 | 0.6479 | +0.0154 | 0.6284 +/- 0.0160 |
| **Logistic Regression** | 0.5085 | 0.7968 | **0.6208** | 0.7417 | 0.8442 | 0.6373 | +0.0165 | 0.6346 +/- 0.0198 |
| **Gradient Boosting** | 0.5695 | 0.6791 | **0.6195** | 0.7786 | 0.8424 | 0.6681 | +0.0486 | 0.6332 +/- 0.0190 |
| **KNN** | 0.4622 | 0.8503 | **0.5989** | 0.6977 | 0.8164 | 0.6327 | +0.0338 | 0.6035 +/- 0.0108 |

![5-Model Comparison](figures/08_model_comparison_metrics.png)

![ROC and Precision-Recall Curves](figures/09_roc_and_pr_curves.png)

![Confusion Matrices](figures/10_confusion_matrices_5models.png)

---

## 2. Class Imbalance Mitigation Impact

Because only `26.54%` of customers churn, standard untuned classifiers favor the majority class and miss true churners (low Recall). Applying `SMOTE` strictly inside CV training folds and `class_weight='balanced'` substantially boosted Recall and F1-Score.

![Class Imbalance Strategy Comparison](figures/05_imbalance_strategy_comparison.png)

---

## 3. Feature Selection (Mutual Information) & PCA Experiments

- **Preprocessed Feature Space:** `34` scaled/encoded dimensions (from raw + 8 behavioral features).
- **PCA Variance Retention:** `13` components capture `90%` variance; `17` components capture `95%` variance.
- **Top 8 Features by Mutual Information (Train Only):**
  - `Contract_Month-to-month`: MI = `0.0883`, RF Importance = `0.1306`
  - `cost_per_service`: MI = `0.0843`, RF Importance = `0.1064`
  - `tenure`: MI = `0.0711`, RF Importance = `0.1150`
  - `Contract_Two year`: MI = `0.0590`, RF Importance = `0.0233`
  - `InternetService_Fiber optic`: MI = `0.0485`, RF Importance = `0.0546`
  - `MonthlyCharges`: MI = `0.0477`, RF Importance = `0.0699`
  - `is_early_tenure`: MI = `0.0433`, RF Importance = `0.0465`
  - `charge_delta`: MI = `0.0431`, RF Importance = `0.0367`

![Feature Selection](figures/06_feature_selection_mi.png)

![PCA Explained Variance](figures/07_pca_explained_variance.png)

### Stage-by-Stage MLflow Highlights (Top Runs per Stage)

| Stage | Model | Strategy | Test Precision | Test Recall | Test F1 | Test Accuracy | Overfit Gap |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Stage 1 - Baseline | Logistic Regression | Baseline (None) | 0.6611 | 0.5321 | 0.5896 | 0.8034 | +0.0096 |
| Stage 1 - Baseline | Gradient Boosting | Baseline (None) | 0.6465 | 0.5134 | 0.5723 | 0.7963 | +0.0704 |
| Stage 2 - Imbalance | SVM | Class Weight Balanced | 0.5380 | 0.7754 | 0.6353 | 0.7637 | +0.0217 |
| Stage 2 - Imbalance | SVM | SMOTE (Train Folds) | 0.5169 | 0.7781 | 0.6211 | 0.7480 | +0.0464 |
| Stage 3 - Feature Selection | Logistic Regression | SelectKBest (k=18) | 0.6544 | 0.5214 | 0.5804 | 0.7999 | +0.0171 |
| Stage 3 - Feature Selection | Gradient Boosting | SelectKBest (k=18) | 0.6519 | 0.5107 | 0.5727 | 0.7977 | +0.0631 |
| Stage 3 - PCA | SVM | PCA 95% (17 PCs) | 0.5295 | 0.7914 | 0.6345 | 0.7580 | +0.0229 |
| Stage 3 - PCA | Logistic Regression | PCA 95% (17 PCs) | 0.5199 | 0.8048 | 0.6317 | 0.7509 | +0.0068 |
| Stage 4 - Tuned | Decision Tree | Tuned (Stratified 5-Fold CV) | 0.5264 | 0.7995 | 0.6348 | 0.7559 | +0.0173 |
| Stage 4 - Tuned | SVM | Tuned (Stratified 5-Fold CV) | 0.5341 | 0.7754 | 0.6325 | 0.7608 | +0.0154 |

---

## 4. Overfitting & Underfitting Analysis

- **Baseline Diagnosis:** Unconstrained `Decision Tree` and unregularized `KNN` memorized training patterns (high `train_f1` vs lower `test_f1`).
- **Mitigation:** Pruning `Decision Tree` (`max_depth` & `min_samples_leaf`), increasing `KNN` neighborhood size, regularizing `SVM`/`Logistic Regression`, and tuning `Gradient Boosting` with subsampling brought `f1_overfit_gap` cleanly under control.

![Overfitting Diagnostics](figures/11_overfitting_train_vs_test.png)

![Champion Learning Curve](figures/12_learning_curves_champion.png)

---

## 5. Retention Intelligence & Proactive Action Playbook

![Interpretable Churn Drivers](figures/13_churn_drivers_interpretability.png)

![Retention Risk Tiers](figures/14_retention_risk_segments.png)

### Risk Tier Breakdown & Recommended Interventions

| Risk Tier | Customers (Test) | Actual Churn Rate | Share of All Churners | Recommended Retention Action |
| :--- | ---: | ---: | ---: | :--- |
| **Low Risk (<0.30)** | 607 | **6.10%** | 9.89% | Standard engagement & loyalty perks; avoid unnecessary discount spend |
| **Medium Risk (0.30-0.60)** | 323 | **21.05%** | 18.18% | Proactive onboarding check-in, AutoPay enrollment incentive, security add-on trial |
| **High Risk (>=0.60)** | 479 | **56.16%** | 71.93% | Immediate retention outreach: annual contract migration offer, Fiber price-lock, TechSupport bundle |