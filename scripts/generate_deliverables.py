"""Generate README.md, Architecture Diagram, Presentation (.pptx), and 2560x1440 Infographic."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image as PILImage
from playwright.sync_api import sync_playwright
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEPI_TRACK_NAME,
    DOCS_ASSETS_DIR,
    DOCS_DIR,
    EDA_SUMMARY_PATH,
    EVALUATION_SUMMARY_PATH,
    FIGURES_DIR,
    INFOGRAPHIC_DIR,
    MLFLOW_HISTORY_CSV_PATH,
    MODEL_METADATA_PATH,
    PCA_SUMMARY_PATH,
    PRESENTATION_DIR,
    PROJECT_TITLE,
    QUALITY_AUDIT_PATH,
)

CHROME_EXECUTABLE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

TEAM_ROSTER = [
    {
        "name": "Amal Mohamed Abdelaleem",
        "role": "Team Leader — Architecture, Pipeline Integration, MLflow & DevOps",
        "branch": "feat/pipeline-mlflow-ops",
        "modules": "run_pipeline.py, predict.py, src/config.py, tests/test_pipeline.py, .github/, CONTRIBUTING.md, README.md",
        "tasks": [
            "Designed end-to-end repository structure and pipeline orchestration (run_pipeline.py, predict.py)",
            "Configured MLflow experiment tracking (SQLite backend + portable CSV history) & champion model packaging",
            "Coordinated GitHub workflow, CI pipeline, automated pytest verification, and team documentation",
        ],
    },
    {
        "name": "Amira Hassan Elshabrawy",
        "role": "Data Engineering, Quality Audit & Exploratory Data Analysis",
        "branch": "feat/data-engineering-eda",
        "modules": "data/, src/data_loader.py, src/eda.py, reports/EDA_Report.md, reports/data_quality_audit.json, reports/eda_summary.json, reports/figures/01..04_*.png",
        "tasks": [
            "Acquired and audited the IBM Telco Customer Churn dataset (7,043 rows, 21 features)",
            "Resolved TotalCharges blank records, standardized redundant service labels, and verified zero missingness",
            "Built EDA visualizations (Matplotlib/Seaborn) and authored reports/EDA_Report.md",
        ],
    },
    {
        "name": "Salma Ahmed Hussien",
        "role": "Feature Engineering, Encoding, Scaling, MI Selection & PCA",
        "branch": "feat/feature-engineering-pca",
        "modules": "src/features.py, reports/feature_selection_ranking.csv, reports/pca_summary.json, reports/figures/05..07_*.png",
        "tasks": [
            "Engineered 8 customer-behavior features inside a leak-free scikit-learn transformer",
            "Built ColumnTransformer with StandardScaler and OneHotEncoder",
            "Executed Mutual Information feature selection and PCA variance retention experiments",
        ],
    },
    {
        "name": "Sara Karam Saeed",
        "role": "Model Training, Class Imbalance Mitigation & Hyperparameter Tuning",
        "branch": "feat/modeling-imbalance-tuning",
        "modules": "src/modeling.py, models/, reports/mlflow_experiment_history.csv",
        "tasks": [
            "Trained and compared Logistic Regression, Decision Tree, KNN, SVM, and Gradient Boosting",
            "Evaluated SMOTE inside CV folds and class_weight='balanced' to mitigate 26.5% churn imbalance",
            "Performed 5-fold StratifiedKFold GridSearchCV tuning across all 5 algorithms",
        ],
    },
    {
        "name": "AbdElrahman Hossam Shaban",
        "role": "Evaluation, Diagnostics, Retention Insights & Deliverables",
        "branch": "feat/evaluation-insights-deliverables",
        "modules": "src/evaluate.py, reports/Model_Comparison_Report.md, reports/evaluation_summary.json, reports/figures/08..14_*.png, notebooks/, presentation/, infographic/, scripts/",
        "tasks": [
            "Evaluated Precision, Recall, F1-score, Accuracy, ROC-AUC, and Confusion Matrices",
            "Conducted Overfitting/Underfitting diagnostics and learning curve validation",
            "Extracted Permutation Importance churn drivers, Risk Tiers, Presentation (.pptx), and DEPI Infographic",
        ],
    },
]


def _load_metrics_context() -> dict[str, Any]:
    return {
        "audit": json.loads(QUALITY_AUDIT_PATH.read_text(encoding="utf-8")),
        "eda": json.loads(EDA_SUMMARY_PATH.read_text(encoding="utf-8")),
        "pca": json.loads(PCA_SUMMARY_PATH.read_text(encoding="utf-8")),
        "eval": json.loads(EVALUATION_SUMMARY_PATH.read_text(encoding="utf-8")),
        "meta": json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8")),
        "mlflow_df": pd.read_csv(MLFLOW_HISTORY_CSV_PATH),
    }


def _img_to_data_uri(img_path: Path) -> str:
    ext = img_path.suffix.lower().lstrip(".")
    mime = "jpeg" if ext in ("jpg", "jpeg") else "png"
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:image/{mime};base64,{b64}"


def _render_html_to_image(
    html_content: str,
    png_path: Path,
    width: int,
    height: int,
    pdf_path: Path | None = None,
) -> None:
    png_path.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        launch_kwargs: dict[str, Any] = {"headless": True}
        if CHROME_EXECUTABLE.exists():
            launch_kwargs["executable_path"] = str(CHROME_EXECUTABLE)
        browser = p.chromium.launch(**launch_kwargs)
        page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
        page.set_content(html_content, wait_until="load")
        page.screenshot(path=str(png_path), full_page=False)
        if pdf_path is not None:
            pdf_path.parent.mkdir(parents=True, exist_ok=True)
            page.pdf(
                path=str(pdf_path),
                width=f"{width}px",
                height=f"{height}px",
                print_background=True,
                margin={"top": "0px", "right": "0px", "bottom": "0px", "left": "0px"},
                page_ranges="1",
            )
        browser.close()


def generate_architecture_diagram(ctx: dict[str, Any]) -> Path:
    """Render crisp 1920x920 workflow/architecture diagram to docs/architecture_workflow.png."""
    meta = ctx["meta"]
    cm = meta["champion_metrics"]
    pca = ctx["pca"]
    audit = ctx["audit"]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', Arial, sans-serif; }}
  body {{
    width: 1920px; height: 920px; overflow: hidden;
    background: linear-gradient(135deg, #F8FAFC 0%, #EFF6FF 100%);
    padding: 42px 54px; display: flex; flex-direction: column; justify-content: space-between;
  }}
  .header {{ display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 3px solid #1D4ED8; padding-bottom: 18px; }}
  .title {{ font-size: 36px; font-weight: 800; color: #0F2B5B; }}
  .subtitle {{ font-size: 18px; color: #475569; margin-top: 6px; }}
  .badge {{ background: #0F2B5B; color: #fff; padding: 10px 20px; border-radius: 999px; font-weight: 700; font-size: 16px; }}
  .flow {{ display: flex; align-items: stretch; justify-content: space-between; gap: 14px; margin: 28px 0; flex: 1; }}
  .stage {{
    flex: 1; background: #fff; border-radius: 18px; padding: 24px 20px;
    border: 1px solid #CBD5E1; box-shadow: 0 10px 26px rgba(15, 43, 91, 0.08);
    display: flex; flex-direction: column; justify-content: space-between;
    border-top: 7px solid var(--accent);
  }}
  .step-num {{
    display: inline-block; background: var(--soft); color: var(--accent);
    font-weight: 800; font-size: 13px; padding: 5px 12px; border-radius: 999px; margin-bottom: 12px;
  }}
  .stage h3 {{ font-size: 21px; color: #0F172A; font-weight: 800; margin-bottom: 12px; line-height: 1.25; }}
  .stage ul {{ list-style: none; display: flex; flex-direction: column; gap: 10px; }}
  .stage li {{ font-size: 15px; color: #334155; padding-left: 16px; position: relative; line-height: 1.4; }}
  .stage li::before {{ content: "▪"; position: absolute; left: 0; color: var(--accent); font-weight: 900; }}
  .pill {{
    margin-top: 16px; padding: 10px 12px; border-radius: 10px; background: var(--soft);
    color: #0F172A; font-size: 13.5px; font-weight: 700; text-align: center;
  }}
  .arrow {{ display: flex; align-items: center; justify-content: center; color: #1D4ED8; font-size: 32px; font-weight: 900; }}
  .footer-bar {{
    background: #0F2B5B; color: #fff; border-radius: 14px; padding: 18px 28px;
    display: flex; justify-content: space-between; align-items: center; font-size: 16px;
  }}
  .footer-bar strong {{ color: #38BDF8; }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <div class="title">End-to-End ML Architecture &amp; Pipeline Workflow</div>
      <div class="subtitle">{PROJECT_TITLE} &bull; Zero-Leakage Scikit-Learn / Imbalanced-Learn Pipeline</div>
    </div>
    <div class="badge">DEPI Track: {DEPI_TRACK_NAME}</div>
  </div>

  <div class="flow">
    <div class="stage" style="--accent:#1D4ED8; --soft:#DBEAFE;">
      <div>
        <span class="step-num">STAGE 1 &bull; INGEST &amp; CLEAN</span>
        <h3>Data Acquisition &amp; Quality Audit</h3>
        <ul>
          <li>IBM Telco Churn CSV ({audit['raw_shape'][0]:,} rows, {audit['raw_shape'][1]} cols)</li>
          <li>Fixed {audit['total_charges_blank_count']} blank TotalCharges (tenure = 0)</li>
          <li>Standardized redundant service labels</li>
          <li>Binary target encoding (Churn = 0/1)</li>
        </ul>
      </div>
      <div class="pill">src/data_loader.py</div>
    </div>

    <div class="arrow">&rarr;</div>

    <div class="stage" style="--accent:#0891B2; --soft:#CFFAFE;">
      <div>
        <span class="step-num">STAGE 2 &bull; EXPLORE</span>
        <h3>Exploratory Data Analysis</h3>
        <ul>
          <li>Class imbalance audit (26.54% Churn)</li>
          <li>Numerical KDE &amp; median spreads</li>
          <li>Contract, Internet &amp; Payment cohort rates</li>
          <li>Correlation matrix across behavior signals</li>
        </ul>
      </div>
      <div class="pill">src/eda.py &bull; 4 Charts</div>
    </div>

    <div class="arrow">&rarr;</div>

    <div class="stage" style="--accent:#6D28D9; --soft:#EDE9FE;">
      <div>
        <span class="step-num">STAGE 3 &bull; FEATURES</span>
        <h3>Behavior Pipeline &amp; Reduction</h3>
        <ul>
          <li>8 custom customer-behavior features</li>
          <li>StandardScaler + OneHotEncoder</li>
          <li>Mutual Information selection (Top K)</li>
          <li>PCA variance check ({pca['components_for_95pct_variance']} PCs = 95%)</li>
        </ul>
      </div>
      <div class="pill">src/features.py &bull; {pca['total_preprocessed_dimensions']} Dims</div>
    </div>

    <div class="arrow">&rarr;</div>

    <div class="stage" style="--accent:#EA580C; --soft:#FFEDD5;">
      <div>
        <span class="step-num">STAGE 4 &bull; MODELING</span>
        <h3>5 Classifiers &amp; Imbalance</h3>
        <ul>
          <li>LR, Decision Tree, KNN, SVM, GradBoost</li>
          <li>SMOTE inside CV folds &amp; class_weight</li>
          <li>5-Fold Stratified GridSearchCV</li>
          <li>Overfitting gap &amp; learning curve checks</li>
        </ul>
      </div>
      <div class="pill">src/modeling.py &bull; {meta['total_mlflow_runs']} MLflow Runs</div>
    </div>

    <div class="arrow">&rarr;</div>

    <div class="stage" style="--accent:#059669; --soft:#D1FAE5;">
      <div>
        <span class="step-num">STAGE 5 &bull; INTELLIGENCE</span>
        <h3>Champion Model &amp; Retention</h3>
        <ul>
          <li>Champion: {meta['champion_model']}</li>
          <li>F1: {cm['test_f1']:.4f} | Recall: {cm['test_recall']:.4f} | AUC: {cm['test_roc_auc']:.4f}</li>
          <li>Permutation Importance &amp; Log-Odds</li>
          <li>Low / Medium / High Risk Playbook</li>
        </ul>
      </div>
      <div class="pill">final_churn_model.joblib &bull; predict.py</div>
    </div>
  </div>

  <div class="footer-bar">
    <div><strong>Experiment Tracking:</strong> MLflow SQLite Store (<code>mlflow.db</code>) + Exported CSV History</div>
    <div><strong>Verification:</strong> Automated <code>pytest</code> Suite &amp; Executed Jupyter Notebook</div>
    <div><strong>Optional Future Extension:</strong> Azure ML Prediction Endpoint</div>
  </div>
</body>
</html>"""

    out_path = DOCS_DIR / "architecture_workflow.png"
    _render_html_to_image(html, out_path, 1920, 920)
    return out_path


def generate_readme(ctx: dict[str, Any]) -> Path:
    """Write comprehensive README.md covering every DEPI and Eng. Baraa requirement."""
    audit = ctx["audit"]
    eda = ctx["eda"]
    pca = ctx["pca"]
    ev = ctx["eval"]
    meta = ctx["meta"]
    cm = meta["champion_metrics"]

    rows_md = []
    for r in ev["tuned_comparison"]:
        badge = " **(Champion)**" if r["model_name"] == ev["champion_model"] else ""
        rows_md.append(
            f"| **{r['model_name']}**{badge} | {r['test_precision']:.4f} | {r['test_recall']:.4f} | "
            f"**{r['test_f1']:.4f}** | {r['test_accuracy']:.4f} | {r['test_roc_auc']:.4f} | {r['f1_overfit_gap']:+.4f} |"
        )

    team_rows = []
    for member in TEAM_ROSTER:
        tasks_str = "<br>".join(f"- {t}" for t in member["tasks"])
        modules_str = f"`{member['branch']}`<br>{member['modules']}"
        team_rows.append(f"| **{member['name']}** | {member['role']} | {modules_str} | {tasks_str} |")

    readme = f"""# {PROJECT_TITLE}

**DEPI (Digital Egypt Pioneers Initiative) — Graduation Capstone Project**  
**Track:** `{DEPI_TRACK_NAME}`  
**Team Leader:** `{TEAM_ROSTER[0]['name']}`

An end-to-end Machine Learning classification and retention intelligence platform that predicts subscription customer churn, tracks all experiments in MLflow, mitigates class imbalance and overfitting, and surfaces interpretable churn drivers for proactive retention interventions.

---

## 1. Problem Statement & Project Objective

- **Business Problem:** A subscription-based company wants to identify customers at high risk of leaving so its retention team can prioritize proactive interventions before revenue is lost (`{eda['churn_rate_pct']}%` historical churn rate across `{audit['raw_shape'][0]:,}` customers).
- **Project Objective:** Build a leak-free, end-to-end classification solution that predicts churn accurately across imbalanced data and translates model behavior into concrete, interpretable retention insights.

---

## 2. System Architecture & End-to-End Workflow

![System Architecture & Pipeline Workflow](docs/architecture_workflow.png)

```mermaid
flowchart LR
    A["Raw Subscription Data<br/>(IBM Telco CSV: 7,043 rows)"] --> B["Data Audit & Cleaning<br/>(src/data_loader.py)"]
    B --> C["Exploratory Data Analysis<br/>(src/eda.py)"]
    C --> D["Behavior Feature Pipeline<br/>(8 Features + Scale + OneHot)"]
    D --> E["Imbalance, Selection & PCA<br/>(SMOTE / Class Weights / MI / PCA)"]
    E --> F["5 ML Classifiers + MLflow<br/>(LR, DT, KNN, SVM, Gradient Boosting)"]
    F --> G["Champion Pipeline & Retention Playbook<br/>(models/final_churn_model.joblib + predict.py)"]
```

---

## 3. Libraries & Technology Stack

| Layer | Libraries / Tools Used |
| :--- | :--- |
| **Core Language** | `Python 3.12` |
| **Data Manipulation & EDA** | `Pandas`, `NumPy`, `Matplotlib`, `Seaborn` |
| **ML Pipeline & Algorithms** | `scikit-learn` (`LogisticRegression`, `DecisionTreeClassifier`, `KNeighborsClassifier`, `SVC`, `GradientBoostingClassifier`, `PCA`, `SelectKBest`, `GridSearchCV`) |
| **Class Imbalance Mitigation** | `imbalanced-learn` (`SMOTE` inside CV training folds) & `class_weight='balanced'` |
| **Experiment Tracking & Persistence** | `MLflow` (`sqlite:///mlflow.db` + exported CSV history), `Joblib` |
| **Testing & Deliverables** | `pytest`, `Jupyter Notebook`, `python-pptx`, `Playwright` |
| **Optional Cloud Extension** | `Azure Machine Learning` Prediction Endpoint (future deployment target) |

---

## 4. Key Model Comparison Results (Held-Out Test Set, `N = {meta['test_rows']:,}`)

- **Final Champion Model:** `{ev['champion_model']}` (`Test F1 = {cm['test_f1']:.4f}`, `Recall = {cm['test_recall']:.4f}`, `Precision = {cm['test_precision']:.4f}`, `Accuracy = {cm['test_accuracy']:.4f}`, `ROC-AUC = {cm['test_roc_auc']:.4f}`, `Overfit Gap = {cm['f1_overfit_gap']:+.4f}`)
- **Total MLflow Tracked Runs:** `{meta['total_mlflow_runs']}` runs across 4 stages (Baseline, Class Imbalance, Feature Selection & PCA, Hyperparameter Tuning).
- **Preprocessed Feature Space:** `{pca['total_preprocessed_dimensions']}` dimensions (including 8 engineered customer-behavior features); `{pca['components_for_95pct_variance']}` PCA components retain `95%` variance.

| Model | Precision | Recall | F1-Score | Accuracy | ROC-AUC | Overfit Gap (Train - Test) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(rows_md)}

### Top Retention Intelligence Findings
1. **Contract Commitment:** Month-to-month contracts exhibit `{eda['categorical_churn_rates_pct']['Contract']['Month-to-month']:.2f}%` churn compared to `{eda['categorical_churn_rates_pct']['Contract']['Two year']:.2f}%` for two-year contracts.
2. **Early-Tenure Vulnerability:** Customers in their first 6 months (`tenure <= 6`) churn at `{eda['early_tenure_churn_rate_pct']:.2f}%` vs `{eda['established_tenure_churn_rate_pct']:.2f}%` for established customers.
3. **Protection & Payment Stickiness:** Lack of `OnlineSecurity` / `TechSupport` and manual `Electronic check` billing strongly elevate churn risk; AutoPay customers churn at `{eda['autopay_churn_rate_pct']:.2f}%` vs `{eda['manual_pay_churn_rate_pct']:.2f}%` for manual payers.

---

## 5. Repository Structure

```text
Customer-Churn-Prediction-Retention-/
├── .github/
│   ├── PULL_REQUEST_TEMPLATE.md
│   └── workflows/ci.yml
├── data/
│   ├── raw/telco_customer_churn.csv
│   └── processed/telco_cleaned.csv
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── features.py
│   ├── modeling.py
│   └── evaluate.py
├── notebooks/
│   └── Customer_Churn_Retention_Intelligence.ipynb
├── models/
│   ├── logistic_regression.joblib
│   ├── decision_tree.joblib
│   ├── knn.joblib
│   ├── svm.joblib
│   ├── gradient_boosting.joblib
│   ├── final_churn_model.joblib
│   └── model_metadata.json
├── reports/
│   ├── EDA_Report.md
│   ├── Model_Comparison_Report.md
│   ├── mlflow_experiment_history.csv
│   └── figures/
├── docs/
│   └── architecture_workflow.png
├── presentation/
│   └── Customer_Churn_Presentation.pptx
├── infographic/
│   ├── DEPI_Churn_Project_Infographic.png
│   └── DEPI_Churn_Project_Infographic.pdf
├── scripts/
│   ├── build_notebook.py
│   └── generate_deliverables.py
├── tests/
│   └── test_pipeline.py
├── CONTRIBUTING.md
├── pytest.ini
├── run_pipeline.py
├── predict.py
├── requirements.txt
└── README.md
```

---

## 6. How to Run the Project

```bash
# 1. Clone the repository
git clone https://github.com/Amalmohamed64/Customer-Churn-Prediction-Retention-.git
cd Customer-Churn-Prediction-Retention-

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full end-to-end pipeline (data cleaning, EDA, 5 models, local mlflow.db, reports)
python run_pipeline.py

# 4. Run live inference demo on sample customer profiles (or pass --input path/to/customers.csv)
python predict.py

# 5. Run automated quality and leakage tests
pytest tests/ -v

# 6. Launch the MLflow Tracking UI (uses local mlflow.db generated by run_pipeline.py;
#    portable experiment history is committed in reports/mlflow_experiment_history.csv)
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

## 7. Team Members & Work Division

See [CONTRIBUTING.md](CONTRIBUTING.md) for the GitHub Flow branching rules, PR checklist, and onboarding commands.

| Team Member | Role | Modules & Branch | Detailed Responsibilities & Deliverables |
| :--- | :--- | :--- | :--- |
{chr(10).join(team_rows)}

---

## 8. Project Deliverables Links

- **Team Collaboration & Branching Guide:** [CONTRIBUTING.md](CONTRIBUTING.md)

- **Executed Notebook:** [notebooks/Customer_Churn_Retention_Intelligence.ipynb](notebooks/Customer_Churn_Retention_Intelligence.ipynb)
- **EDA Report:** [reports/EDA_Report.md](reports/EDA_Report.md)
- **Model Comparison & Retention Report:** [reports/Model_Comparison_Report.md](reports/Model_Comparison_Report.md)
- **MLflow Experiment History:** [reports/mlflow_experiment_history.csv](reports/mlflow_experiment_history.csv)
- **Presentation Slides:** [presentation/Customer_Churn_Presentation.pptx](presentation/Customer_Churn_Presentation.pptx)
- **16:9 Project Infographic:** [infographic/DEPI_Churn_Project_Infographic.png](infographic/DEPI_Churn_Project_Infographic.png)
"""
    out = PROJECT_ROOT / "README.md"
    out.write_text(readme, encoding="utf-8")
    return out


def _add_slide_header(slide: Any, title: str, subtitle: str, depi_logo: Path) -> None:
    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = RGBColor(15, 43, 91)
    bar.line.fill.background()

    if depi_logo.exists():
        slide.shapes.add_picture(str(depi_logo), Inches(0.25), Inches(0.10), height=Inches(0.75))

    tb = slide.shapes.add_textbox(Inches(1.65), Inches(0.10), Inches(9.5), Inches(0.75))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.size = Pt(22)
    p0.font.bold = True
    p0.font.color.rgb = RGBColor(255, 255, 255)

    p1 = tf.add_paragraph()
    p1.text = subtitle
    p1.font.size = Pt(11.5)
    p1.font.color.rgb = RGBColor(147, 197, 253)

    # Track pill on right
    pill = slide.shapes.add_textbox(Inches(10.6), Inches(0.25), Inches(2.5), Inches(0.45))
    ptf = pill.text_frame
    pp = ptf.paragraphs[0]
    pp.alignment = PP_ALIGN.RIGHT
    pp.text = f"DEPI | {DEPI_TRACK_NAME}"
    pp.font.size = Pt(10)
    pp.font.bold = True
    pp.font.color.rgb = RGBColor(56, 189, 248)


def _add_bullets_card(slide: Any, left: float, top: float, width: float, height: float, heading: str, bullets: list[str], accent_rgb: tuple[int, int, int]) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = RGBColor(248, 250, 252)
    card.line.color.rgb = RGBColor(203, 213, 225)
    card.line.width = Pt(1)

    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(0.12), Inches(height))
    strip.fill.solid()
    strip.fill.fore_color.rgb = RGBColor(*accent_rgb)
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.25), Inches(top + 0.14), Inches(width - 0.4), Inches(height - 0.28))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.size = Pt(15)
    p0.font.bold = True
    p0.font.color.rgb = RGBColor(*accent_rgb)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.size = Pt(12)
        p.font.color.rgb = RGBColor(30, 41, 59)
        p.space_before = Pt(6)


def _add_fitted_picture(
    slide: Any,
    img_path: Path,
    left: float,
    top: float,
    max_width: float,
    max_height: float,
) -> None:
    """Place an image preserving aspect ratio centered inside (max_width, max_height)."""
    if not img_path.exists():
        return
    with PILImage.open(img_path) as im:
        px_w, px_h = im.size
    ratio = px_w / max(px_h, 1)
    if max_width / max_height >= ratio:
        h = max_height
        w = h * ratio
    else:
        w = max_width
        h = w / ratio
    x = left + (max_width - w) / 2.0
    y = top + (max_height - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def generate_presentation(ctx: dict[str, Any]) -> Path:
    """Create 10-slide widescreen PowerPoint presentation for the final DEPI defense."""
    depi_logo = DOCS_ASSETS_DIR / "depi_logo.jpeg"
    mcit_logo = DOCS_ASSETS_DIR / "mcit_logo.jpeg"
    audit = ctx["audit"]
    eda = ctx["eda"]
    pca = ctx["pca"]
    ev = ctx["eval"]
    meta = ctx["meta"]
    cm = meta["champion_metrics"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # --- Slide 1: Title Slide ---
    s1 = prs.slides.add_slide(blank_layout)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = RGBColor(15, 43, 91)
    bg.line.fill.background()

    # White header banner for logos
    banner = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.15))
    banner.fill.solid()
    banner.fill.fore_color.rgb = RGBColor(255, 255, 255)
    banner.line.fill.background()

    if depi_logo.exists():
        s1.shapes.add_picture(str(depi_logo), Inches(0.45), Inches(0.12), height=Inches(0.9))
    if mcit_logo.exists():
        s1.shapes.add_picture(str(mcit_logo), Inches(10.85), Inches(0.14), height=Inches(0.85))

    hdr_tb = s1.shapes.add_textbox(Inches(2.5), Inches(0.22), Inches(8.0), Inches(0.7))
    htf = hdr_tb.text_frame
    hp = htf.paragraphs[0]
    hp.alignment = PP_ALIGN.CENTER
    hp.text = f"Digital Egypt Pioneers Initiative (DEPI)  |  Track: {DEPI_TRACK_NAME}"
    hp.font.size = Pt(16)
    hp.font.bold = True
    hp.font.color.rgb = RGBColor(15, 43, 91)

    title_tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.8), Inches(11.5), Inches(2.2))
    ttf = title_tb.text_frame
    ttf.word_wrap = True
    tp0 = ttf.paragraphs[0]
    tp0.text = PROJECT_TITLE
    tp0.font.size = Pt(38)
    tp0.font.bold = True
    tp0.font.color.rgb = RGBColor(255, 255, 255)

    tp1 = ttf.add_paragraph()
    tp1.text = "End-to-End Machine Learning Classification, MLflow Experimentation & Proactive Retention Intelligence"
    tp1.font.size = Pt(18)
    tp1.font.color.rgb = RGBColor(147, 197, 253)
    tp1.space_before = Pt(14)

    roster_box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.9), Inches(4.4), Inches(11.5), Inches(2.3))
    roster_box.fill.solid()
    roster_box.fill.fore_color.rgb = RGBColor(23, 58, 118)
    roster_box.line.color.rgb = RGBColor(56, 189, 248)
    rtb = s1.shapes.add_textbox(Inches(1.2), Inches(4.55), Inches(10.9), Inches(2.0))
    rtf = rtb.text_frame
    rtf.word_wrap = True
    rp0 = rtf.paragraphs[0]
    rp0.text = "Capstone Project Team (5 Members)"
    rp0.font.size = Pt(15)
    rp0.font.bold = True
    rp0.font.color.rgb = RGBColor(56, 189, 248)
    for m in TEAM_ROSTER:
        rp = rtf.add_paragraph()
        rp.text = f"• {m['name']}  —  {m['role']}"
        rp.font.size = Pt(13)
        rp.font.color.rgb = RGBColor(241, 245, 249)
        rp.space_before = Pt(4)

    # --- Slide 2: Business Problem & Objective ---
    s2 = prs.slides.add_slide(blank_layout)
    _add_slide_header(s2, "Business Problem & Project Objective", "Why Proactive Churn Prediction Matters for Subscription Revenue", depi_logo)
    _add_bullets_card(
        s2, 0.5, 1.3, 5.9, 2.7, "The Business Challenge",
        [
            f"Subscription cohort of {audit['raw_shape'][0]:,} customers loses {eda['churn_rate_pct']}% ({eda['churned_count']:,} churners).",
            "Acquiring new subscribers costs significantly more than retaining existing at-risk accounts.",
            "Without early risk scoring, retention teams react after cancellation instead of intervening proactively.",
        ],
        (234, 88, 12),
    )
    _add_bullets_card(
        s2, 6.8, 1.3, 6.0, 2.7, "Project Objective & Success Criteria",
        [
            "Build an end-to-end leak-free ML classification pipeline predicting customer churn probability.",
            "Compare 5 required classifiers (LR, DT, KNN, SVM, Gradient Boosting) tracked via MLflow.",
            "Deliver interpretable churn drivers and actionable risk tiers for targeted retention outreach.",
        ],
        (29, 78, 216),
    )
    _add_bullets_card(
        s2, 0.5, 4.3, 12.3, 2.7, "Key Early Business Signals Discovered",
        [
            f"Contract Vulnerability: Month-to-month customers churn at {eda['categorical_churn_rates_pct']['Contract']['Month-to-month']:.1f}% vs {eda['categorical_churn_rates_pct']['Contract']['Two year']:.1f}% on Two-Year contracts.",
            f"Onboarding Risk: Early-tenure accounts (<= 6 months) churn at {eda['early_tenure_churn_rate_pct']:.1f}% vs {eda['established_tenure_churn_rate_pct']:.1f}% for established users.",
            f"Payment Friction: Manual payment users churn at {eda['manual_pay_churn_rate_pct']:.1f}% vs {eda['autopay_churn_rate_pct']:.1f}% for AutoPay subscribers.",
        ],
        (5, 150, 105),
    )

    # --- Slide 3: End-to-End Architecture & Workflow ---
    s3 = prs.slides.add_slide(blank_layout)
    _add_slide_header(s3, "End-to-End Architecture & Workflow", "Reproducible Zero-Leakage ML Pipeline Tracked in MLflow", depi_logo)
    arch_img = DOCS_DIR / "architecture_workflow.png"
    _add_fitted_picture(s3, arch_img, 0.45, 1.15, 12.43, 6.05)

    # --- Slide 4: Data Audit, Cleaning & EDA Insights ---
    s4 = prs.slides.add_slide(blank_layout)
    _add_slide_header(s4, "Data Audit, Cleaning & Exploratory Insights", "IBM Telco Customer Churn Dataset (7,043 Customers, 21 Raw Features)", depi_logo)
    _add_bullets_card(
        s4, 0.45, 1.15, 12.4, 1.45, "Data Quality Remediation Summary",
        [
            f"Fixed {audit['total_charges_blank_count']} hidden whitespace blanks in TotalCharges (all at tenure = 0 -> imputed 0.0) & standardized 'No internet/phone service' labels -> 0 nulls remaining.",
            f"Identified 2.77:1 moderate class imbalance ({eda['retained_count']:,} Retained vs {eda['churned_count']:,} Churned), guiding Stratified CV & SMOTE/class-weight mitigation.",
        ],
        (8, 145, 178),
    )
    _add_fitted_picture(s4, FIGURES_DIR / "01_target_class_imbalance.png", 0.45, 2.75, 5.95, 4.4)
    _add_fitted_picture(s4, FIGURES_DIR / "03_categorical_churn_rates.png", 6.55, 2.75, 6.35, 4.4)

    # --- Slide 5: Customer-Behavior Feature Engineering ---
    s5 = prs.slides.add_slide(blank_layout)
    _add_slide_header(s5, "Customer-Behavior Feature Engineering Pipeline", "8 Domain Behavioral Signals Encapsulated in Leak-Free Scikit-Learn Pipeline", depi_logo)
    _add_bullets_card(
        s5, 0.5, 1.25, 6.0, 5.7, "8 Engineered Behavioral Features",
        [
            "total_services: Total active core + add-on services (0-8).",
            "protection_services: Security/Backup/Device/TechSupport stickiness (0-4).",
            "streaming_services: Entertainment bundle count (0-2).",
            "avg_monthly_spend: Historical TotalCharges / tenure baseline.",
            "charge_delta: MonthlyCharges - avg_monthly_spend (price-shock signal).",
            "cost_per_service: Monthly spend normalized by subscribed services.",
            "is_early_tenure: Binary vulnerability flag for tenure <= 6 months.",
            "is_autopay: Automatic vs manual billing commitment indicator.",
        ],
        (109, 40, 217),
    )
    _add_fitted_picture(s5, FIGURES_DIR / "04_correlation_heatmap.png", 6.75, 1.25, 6.1, 5.7)

    # --- Slide 6: Imbalance, Feature Selection & PCA ---
    s6 = prs.slides.add_slide(blank_layout)
    _add_slide_header(s6, "Class Imbalance, Feature Selection & PCA Analysis", "Leak-Free Experiments Fitted Strictly on Training Folds", depi_logo)
    _add_fitted_picture(s6, FIGURES_DIR / "05_imbalance_strategy_comparison.png", 0.45, 1.15, 6.15, 3.95)
    _add_fitted_picture(s6, FIGURES_DIR / "07_pca_explained_variance.png", 6.75, 1.15, 6.15, 3.95)
    _add_bullets_card(
        s6, 0.45, 5.25, 12.45, 1.85, "Key Experimental Findings",
        [
            "SMOTE & class_weight='balanced' substantially boosted minority-class Churn Recall across linear, kernel, and distance models.",
            f"PCA compressed {pca['total_preprocessed_dimensions']} scaled/encoded dimensions to {pca['components_for_95pct_variance']} PCs (95% variance) with competitive accuracy vs full feature space.",
        ],
        (29, 78, 216),
    )

    # --- Slide 7: 5-Model Comparison & Evaluation ---
    s7 = prs.slides.add_slide(blank_layout)
    _add_slide_header(s7, "5-Model Comparison & Held-Out Test Evaluation", f"Champion Model: {ev['champion_model']} (F1 = {cm['test_f1']:.4f}, Recall = {cm['test_recall']:.4f}, ROC-AUC = {cm['test_roc_auc']:.4f})", depi_logo)
    _add_fitted_picture(s7, FIGURES_DIR / "08_model_comparison_metrics.png", 0.45, 1.12, 6.35, 3.6)
    _add_fitted_picture(s7, FIGURES_DIR / "09_roc_and_pr_curves.png", 6.95, 1.12, 5.95, 3.6)

    # Compact Metrics Table at bottom
    rows_n = len(ev["tuned_comparison"]) + 1
    tbl_shape = s7.shapes.add_table(rows_n, 7, Inches(0.45), Inches(4.85), Inches(12.45), Inches(2.2))
    tbl = tbl_shape.table
    headers = ["Model", "Precision", "Recall", "F1-Score", "Accuracy", "ROC-AUC", "Overfit Gap"]
    for c_idx, h in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(15, 43, 91)
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = RGBColor(255, 255, 255)
    for r_idx, r in enumerate(ev["tuned_comparison"], start=1):
        vals = [
            r["model_name"] + (" *" if r["model_name"] == ev["champion_model"] else ""),
            f"{r['test_precision']:.4f}",
            f"{r['test_recall']:.4f}",
            f"{r['test_f1']:.4f}",
            f"{r['test_accuracy']:.4f}",
            f"{r['test_roc_auc']:.4f}",
            f"{r['f1_overfit_gap']:+.4f}",
        ]
        for c_idx, val in enumerate(vals):
            cell = tbl.cell(r_idx, c_idx)
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.size = Pt(10.5)
            if r["model_name"] == ev["champion_model"]:
                p.font.bold = True
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(219, 234, 254)

    # --- Slide 8: Overfitting Diagnostics & MLflow Tracking ---
    s8 = prs.slides.add_slide(blank_layout)
    _add_slide_header(s8, "Overfitting Analysis & MLflow Experiment Tracking", f"{meta['total_mlflow_runs']} Runs Tracked Across 4 Stages with Train-vs-Test Generalization Control", depi_logo)
    _add_fitted_picture(s8, FIGURES_DIR / "11_overfitting_train_vs_test.png", 0.45, 1.15, 6.6, 3.95)
    _add_fitted_picture(s8, FIGURES_DIR / "12_learning_curves_champion.png", 7.2, 1.15, 5.65, 3.95)
    _add_bullets_card(
        s8, 0.45, 5.25, 12.45, 1.85, "Generalization & Reproducibility Verification",
        [
            "Untuned Decision Tree overfitted heavily on training folds; depth pruning (max_depth & min_samples_leaf) eliminated excessive variance.",
            f"Champion {ev['champion_model']} converges cleanly on the learning curve with minimal Train-Test F1 gap ({cm['f1_overfit_gap']:+.4f}), logged in mlflow.db.",
        ],
        (109, 40, 217),
    )

    # --- Slide 9: Retention Intelligence & Action Plan ---
    s9 = prs.slides.add_slide(blank_layout)
    _add_slide_header(s9, "Retention Intelligence & Proactive Action Plan", "Interpretable Churn Drivers & Risk-Tier Targeting Strategy", depi_logo)
    _add_fitted_picture(s9, FIGURES_DIR / "13_churn_drivers_interpretability.png", 0.45, 1.15, 6.5, 3.95)
    _add_fitted_picture(s9, FIGURES_DIR / "14_retention_risk_segments.png", 7.1, 1.15, 5.8, 3.95)
    _add_bullets_card(
        s9, 0.45, 5.25, 12.45, 1.85, "Actionable Retention Playbook by Risk Tier",
        [
            "High Risk (>= 0.60): Immediate outreach offering 1-year contract upgrade discount, Fiber price-lock, and complimentary TechSupport/OnlineSecurity.",
            "Medium Risk (0.30-0.60): Automated 90-day onboarding check-in + AutoPay incentive | Low Risk (< 0.30): Standard loyalty engagement (save discount budget).",
        ],
        (5, 150, 105),
    )

    # --- Slide 10: Team Division of Work ---
    s10 = prs.slides.add_slide(blank_layout)
    _add_slide_header(s10, "Team Work Division & Individual Ownership", "5-Member Collaborative Execution Across DEPI Capstone Deliverables", depi_logo)
    card_positions = [
        (0.45, 1.25, 6.0, 1.85, (15, 43, 91)),
        (6.85, 1.25, 6.0, 1.85, (8, 145, 178)),
        (0.45, 3.25, 6.0, 1.85, (109, 40, 217)),
        (6.85, 3.25, 6.0, 1.85, (234, 88, 12)),
        (0.45, 5.25, 12.4, 1.85, (5, 150, 105)),
    ]
    for member, (l, t, w, h, col) in zip(TEAM_ROSTER, card_positions):
        _add_bullets_card(s10, l, t, w, h, f"{member['name']} — {member['role']}", member["tasks"], col)

    out_path = PRESENTATION_DIR / "Customer_Churn_Presentation.pptx"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    return out_path


def generate_infographic(ctx: dict[str, Any]) -> tuple[Path, Path]:
    """Render single-slide 2560x1440 (16:9) DEPI Infographic PNG & PDF per Template Guide."""
    depi_logo = DOCS_ASSETS_DIR / "depi_logo.jpeg"
    logo_uri = _img_to_data_uri(depi_logo) if depi_logo.exists() else ""

    audit = ctx["audit"]
    eda = ctx["eda"]
    pca = ctx["pca"]
    ev = ctx["eval"]
    meta = ctx["meta"]
    cm = meta["champion_metrics"]

    # Build strictly grounded, zero-paragraph horizontal roadmap slide (2560 x 1440)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', 'Inter', Arial, sans-serif; }}
  html, body {{
    width: 2560px; height: 1440px; overflow: hidden;
    background: linear-gradient(145deg, #F8FAFC 0%, #EEF4FF 55%, #F1F5F9 100%);
    color: #0F172A;
  }}
  .slide {{
    width: 2560px; height: 1440px; padding: 26px 46px 28px 46px;
    display: flex; flex-direction: column; justify-content: space-between; gap: 18px;
  }}

  /* STEP 0: Header (~8% of 1440px = ~115px) */
  .header {{
    height: 115px; display: flex; align-items: center; justify-content: space-between;
    background: rgba(255, 255, 255, 0.92); backdrop-filter: blur(8px);
    border: 1.5px solid #CBD5E1; border-radius: 20px; padding: 14px 30px;
    box-shadow: 0 10px 28px rgba(15, 43, 91, 0.08);
  }}
  .depi-brand {{ display: flex; align-items: center; gap: 20px; }}
  .depi-brand img {{ height: 82px; width: auto; border-radius: 10px; }}
  .depi-meta {{ border-left: 3px solid #1D4ED8; padding-left: 18px; }}
  .depi-meta .org {{ font-size: 17px; font-weight: 800; color: #0F2B5B; letter-spacing: 0.4px; }}
  .depi-meta .track-lbl {{ font-size: 14px; color: #64748B; font-weight: 700; margin-top: 2px; text-transform: uppercase; }}
  .depi-meta .track-val {{ font-size: 20px; font-weight: 800; color: #1D4ED8; }}

  .project-header {{ text-align: right; max-width: 1450px; }}
  .project-header h1 {{
    font-size: 38px; font-weight: 900; letter-spacing: -0.5px;
    background: linear-gradient(90deg, #0F2B5B 0%, #1D4ED8 55%, #0891B2 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }}
  .project-header p {{ font-size: 19px; color: #334155; font-weight: 600; margin-top: 4px; }}

  /* SECTION LABEL */
  .sec-bar {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; }}
  .sec-title {{
    font-size: 18px; font-weight: 800; color: #0F2B5B; text-transform: uppercase;
    letter-spacing: 1.4px; display: flex; align-items: center; gap: 10px;
  }}
  .sec-title .dot {{ width: 12px; height: 12px; border-radius: 50%; background: #1D4ED8; display: inline-block; }}
  .sec-kpi {{ font-size: 16px; font-weight: 700; color: #059669; background: #ECFDF5; border: 1px solid #A7F3D0; padding: 5px 16px; border-radius: 999px; }}

  /* LEFT-TO-RIGHT ROADMAP (7 BLOCKS) */
  .roadmap-row {{
    display: flex; align-items: stretch; justify-content: space-between; gap: 12px; height: 470px;
  }}
  .rm-card {{
    flex: 1; background: rgba(255, 255, 255, 0.94); border-radius: 20px; padding: 24px 20px;
    border: 1.5px solid #CBD5E1; border-top: 8px solid var(--c);
    box-shadow: 0 12px 30px rgba(15, 43, 91, 0.07);
    display: flex; flex-direction: column; justify-content: space-between;
  }}
  .rm-top {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px; }}
  .icon-box {{
    width: 58px; height: 58px; border-radius: 16px; background: var(--bg);
    display: flex; align-items: center; justify-content: center; color: var(--c);
  }}
  .step-tag {{
    font-size: 14px; font-weight: 800; color: var(--c); background: var(--bg);
    padding: 5px 12px; border-radius: 999px;
  }}
  .rm-card h2 {{ font-size: 24px; font-weight: 800; color: #0F172A; margin-bottom: 16px; line-height: 1.2; }}
  .kw-list {{ list-style: none; display: flex; flex-direction: column; gap: 14px; }}
  .kw-list li {{
    font-size: 18px; font-weight: 600; color: #1E293B; padding: 10px 14px;
    background: #F8FAFC; border-left: 4px solid var(--c); border-radius: 8px;
  }}
  .rm-foot {{
    font-size: 14.5px; font-weight: 800; color: var(--c); background: var(--bg);
    padding: 9px 12px; border-radius: 10px; text-align: center;
  }}
  .rm-arrow {{ display: flex; align-items: center; justify-content: center; color: #1D4ED8; font-size: 32px; font-weight: 900; width: 22px; }}

  /* MIDDLE BAND: ML SYSTEM ARCHITECTURE + AI COMPONENTS & METRICS */
  .middle-grid {{
    display: grid; grid-template-columns: 1.55fr 1fr; gap: 24px; height: 390px;
  }}
  .panel {{
    background: rgba(255, 255, 255, 0.94); border: 1.5px solid #CBD5E1; border-radius: 20px;
    padding: 22px 26px; box-shadow: 0 12px 28px rgba(15, 43, 91, 0.06);
    display: flex; flex-direction: column; justify-content: space-between;
  }}
  .arch-flow {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; margin: 12px 0; flex: 1; }}
  .arch-node {{
    flex: 1; height: 220px; background: linear-gradient(180deg, #FFFFFF 0%, var(--bg) 100%);
    border: 2px solid var(--c); border-radius: 16px; padding: 16px 12px;
    display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; gap: 10px;
  }}
  .arch-node svg {{ width: 38px; height: 38px; color: var(--c); }}
  .arch-node .an-title {{ font-size: 17px; font-weight: 800; color: #0F172A; }}
  .arch-node .an-sub {{ font-size: 14px; font-weight: 600; color: #475569; line-height: 1.35; }}
  .arch-conn {{ font-size: 26px; font-weight: 900; color: #0891B2; }}

  /* AI COMPONENTS / CHAMPION SCORECARD */
  .ai-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; flex: 1; margin-top: 8px; }}
  .ai-tile {{
    background: #F8FAFC; border: 1.5px solid #E2E8F0; border-left: 6px solid var(--c);
    border-radius: 14px; padding: 14px 16px; display: flex; flex-direction: column; justify-content: center;
  }}
  .ai-tile .t-lbl {{ font-size: 14px; font-weight: 800; color: var(--c); text-transform: uppercase; }}
  .ai-tile .t-val {{ font-size: 22px; font-weight: 900; color: #0F172A; margin-top: 4px; }}
  .ai-tile .t-sub {{ font-size: 14.5px; font-weight: 600; color: #475569; margin-top: 3px; }}

  /* BOTTOM BAND: TECH STACK + TIMELINE + PROJECT OUTCOMES */
  .bottom-grid {{
    display: grid; grid-template-columns: 1.05fr 1fr 1.25fr; gap: 22px; height: 270px;
  }}
  .badges-wrap {{ display: flex; flex-wrap: wrap; gap: 10px; align-content: center; flex: 1; }}
  .tech-badge {{
    padding: 9px 16px; border-radius: 10px; font-size: 16px; font-weight: 800;
    background: #EFF6FF; color: #0F2B5B; border: 1.5px solid #BFDBFE;
  }}
  .tech-badge.accent {{ background: #EDE9FE; color: #5B21B6; border-color: #DDD6FE; }}
  .tech-badge.teal {{ background: #ECFEFF; color: #155E75; border-color: #A5F3FC; }}

  .timeline-steps {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; flex: 1; }}
  .tl-item {{
    flex: 1; background: #F8FAFC; border: 1.5px solid #CBD5E1; border-top: 5px solid var(--c);
    border-radius: 12px; padding: 14px 10px; text-align: center; height: 148px;
    display: flex; flex-direction: column; justify-content: center; gap: 6px;
  }}
  .tl-item .tl-p {{ font-size: 13px; font-weight: 800; color: var(--c); }}
  .tl-item .tl-n {{ font-size: 16px; font-weight: 800; color: #0F172A; }}
  .tl-item .tl-k {{ font-size: 13.5px; color: #475569; font-weight: 600; }}

  .outcomes-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; flex: 1; align-content: center; }}
  .out-pill {{
    background: #ECFDF5; border: 1.5px solid #A7F3D0; color: #065F46;
    border-radius: 10px; padding: 10px 14px; font-size: 15.5px; font-weight: 800;
    display: flex; align-items: center; gap: 8px;
  }}
  .out-pill.future {{
    grid-column: span 2; background: #FFF7ED; border-color: #FED7AA; color: #9A3412;
  }}
</style>
</head>
<body>
<div class="slide">

  <!-- MANDATORY DEPI HEADER -->
  <header class="header">
    <div class="depi-brand">
      {f'<img src="{logo_uri}" alt="DEPI Logo">' if logo_uri else '<div style="font-size:28px;font-weight:900;color:#0F2B5B;">DEPI</div>'}
      <div class="depi-meta">
        <div class="org">DEPI &bull; Digital Egypt Pioneers Initiative</div>
        <div class="track-lbl">Track:</div>
        <div class="track-val">{DEPI_TRACK_NAME}</div>
      </div>
    </div>
    <div class="project-header">
      <h1>{PROJECT_TITLE}</h1>
      <p>End-to-End Churn Classification, Experiment Tracking &amp; Proactive Retention Insights</p>
    </div>
  </header>

  <!-- LEFT-TO-RIGHT ROADMAP -->
  <div>
    <div class="sec-bar">
      <div class="sec-title"><span class="dot"></span> End-to-End Project Roadmap</div>
      <div class="sec-kpi">Champion: {ev['champion_model']} &bull; Test F1: {cm['test_f1']:.3f} &bull; Recall: {cm['test_recall']:.3f} &bull; ROC-AUC: {cm['test_roc_auc']:.3f}</div>
    </div>
    <div class="roadmap-row">
      <!-- 1. Business Problem -->
      <div class="rm-card" style="--c:#EA580C; --bg:#FFEDD5;">
        <div>
          <div class="rm-top">
            <div class="icon-box">
              <svg width="32" height="32" fill="none" stroke="currentColor" stroke-width="2.2" viewBox="0 0 24 24"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>
            </div>
            <span class="step-tag">01 PROBLEM</span>
          </div>
          <h2>Business Problem</h2>
          <ul class="kw-list">
            <li>High Subscription Churn</li>
            <li>Reactive Retention Cost</li>
            <li>{eda['churn_rate_pct']}% Churn Rate</li>
          </ul>
        </div>
        <div class="rm-foot">{eda['churned_count']:,} / {eda['total_customers']:,} At-Risk Accounts</div>
      </div>

      <div class="rm-arrow">&rarr;</div>

      <!-- 2. Proposed Solution -->
      <div class="rm-card" style="--c:#1D4ED8; --bg:#DBEAFE;">
        <div>
          <div class="rm-top">
            <div class="icon-box">
              <svg width="32" height="32" fill="none" stroke="currentColor" stroke-width="2.2" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>
            </div>
            <span class="step-tag">02 SOLUTION</span>
          </div>
          <h2>Proposed Solution</h2>
          <ul class="kw-list">
            <li>End-to-End Classifier</li>
            <li>Churn Risk Scoring</li>
            <li>Interpretable Drivers</li>
          </ul>
        </div>
        <div class="rm-foot">Proactive Retention Targeting</div>
      </div>

      <div class="rm-arrow">&rarr;</div>

      <!-- 3. Data & EDA -->
      <div class="rm-card" style="--c:#0891B2; --bg:#CFFAFE;">
        <div>
          <div class="rm-top">
            <div class="icon-box">
              <svg width="32" height="32" fill="none" stroke="currentColor" stroke-width="2.2" viewBox="0 0 24 24"><path d="M3 3v18h18"/><rect x="7" y="10" width="3" height="7"/><rect x="12" y="6" width="3" height="11"/><rect x="17" y="13" width="3" height="4"/></svg>
            </div>
            <span class="step-tag">03 DATA &amp; EDA</span>
          </div>
          <h2>Cleaning &amp; EDA</h2>
          <ul class="kw-list">
            <li>Fixed {audit['total_charges_blank_count']} Blank Charges</li>
            <li>Unified Service Labels</li>
            <li>Cohort &amp; Skew Plots</li>
          </ul>
        </div>
        <div class="rm-foot">0 Missing Values Post-Clean</div>
      </div>

      <div class="rm-arrow">&rarr;</div>

      <!-- 4. Feature Pipeline -->
      <div class="rm-card" style="--c:#6D28D9; --bg:#EDE9FE;">
        <div>
          <div class="rm-top">
            <div class="icon-box">
              <svg width="32" height="32" fill="none" stroke="currentColor" stroke-width="2.2" viewBox="0 0 24 24"><rect x="3" y="3" width="6" height="6" rx="1"/><rect x="15" y="3" width="6" height="6" rx="1"/><rect x="9" y="15" width="6" height="6" rx="1"/><path d="M6 9v3a2 2 0 0 0 2 2h8a2 2 0 0 0 2-2V9"/><path d="M12 14v1"/></svg>
            </div>
            <span class="step-tag">04 FEATURES</span>
          </div>
          <h2>Feature Pipeline</h2>
          <ul class="kw-list">
            <li>8 Behavior Features</li>
            <li>OneHot &amp; StandardScaler</li>
            <li>MI Selection &amp; PCA</li>
          </ul>
        </div>
        <div class="rm-foot">{pca['total_preprocessed_dimensions']} Dims &bull; {pca['components_for_95pct_variance']} PCs (95%)</div>
      </div>

      <div class="rm-arrow">&rarr;</div>

      <!-- 5. ML Models & Imbalance -->
      <div class="rm-card" style="--c:#0F2B5B; --bg:#E0E7FF;">
        <div>
          <div class="rm-top">
            <div class="icon-box">
              <svg width="32" height="32" fill="none" stroke="currentColor" stroke-width="2.2" viewBox="0 0 24 24"><path d="M12 2a4 4 0 0 0-4 4v1a3 3 0 0 0-3 3v2a3 3 0 0 0 2 2.83V17a3 3 0 0 0 3 3h4a3 3 0 0 0 3-3v-2.17A3 3 0 0 0 19 12v-2a3 3 0 0 0-3-3V6a4 4 0 0 0-4-4z"/><path d="M9 12h6"/><path d="M12 9v6"/></svg>
            </div>
            <span class="step-tag">05 MODELING</span>
          </div>
          <h2>5 ML Models</h2>
          <ul class="kw-list">
            <li>LR, DT, KNN, SVM, GB</li>
            <li>SMOTE &amp; Class Weights</li>
            <li>5-Fold Stratified CV</li>
          </ul>
        </div>
        <div class="rm-foot">{meta['total_mlflow_runs']} Runs Logged in MLflow</div>
      </div>

      <div class="rm-arrow">&rarr;</div>

      <!-- 6. Evaluation & Overfit Control -->
      <div class="rm-card" style="--c:#0891B2; --bg:#CFFAFE;">
        <div>
          <div class="rm-top">
            <div class="icon-box">
              <svg width="32" height="32" fill="none" stroke="currentColor" stroke-width="2.2" viewBox="0 0 24 24"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>
            </div>
            <span class="step-tag">06 EVALUATE</span>
          </div>
          <h2>Metrics &amp; Control</h2>
          <ul class="kw-list">
            <li>Precision &amp; Recall</li>
            <li>F1-Score &amp; Accuracy</li>
            <li>Overfit Gap Analysis</li>
          </ul>
        </div>
        <div class="rm-foot">F1: {cm['test_f1']:.3f} | Gap: {cm['f1_overfit_gap']:+.3f}</div>
      </div>

      <div class="rm-arrow">&rarr;</div>

      <!-- 7. Retention Intelligence -->
      <div class="rm-card" style="--c:#059669; --bg:#D1FAE5;">
        <div>
          <div class="rm-top">
            <div class="icon-box">
              <svg width="32" height="32" fill="none" stroke="currentColor" stroke-width="2.2" viewBox="0 0 24 24"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>
            </div>
            <span class="step-tag">07 INSIGHTS</span>
          </div>
          <h2>Retention Action</h2>
          <ul class="kw-list">
            <li>Contract &amp; Tenure Risk</li>
            <li>Price-Shock Signals</li>
            <li>3-Tier Outreach Plan</li>
          </ul>
        </div>
        <div class="rm-foot">Targeted Retention Playbook</div>
      </div>
    </div>
  </div>

  <!-- MIDDLE SECTION: ACTUAL ML ARCHITECTURE + AI / EVALUATION COMPONENTS -->
  <div class="middle-grid">
    <div class="panel">
      <div class="sec-title"><span class="dot" style="background:#0891B2;"></span> Actual ML System Architecture (Leak-Free Pipeline)</div>
      <div class="arch-flow">
        <div class="arch-node" style="--c:#1D4ED8; --bg:#EFF6FF;">
          <svg fill="none" stroke="currentColor" stroke-width="2.2" viewBox="0 0 24 24"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/></svg>
          <div class="an-title">Raw CSV Data</div>
          <div class="an-sub">7,043 Telco Records<br>Audit &amp; Cleaning</div>
        </div>
        <div class="arch-conn">&rarr;</div>
        <div class="arch-node" style="--c:#6D28D9; --bg:#F5F3FF;">
          <svg fill="none" stroke="currentColor" stroke-width="2.2" viewBox="0 0 24 24"><path d="M12 3v18"/><path d="M3 12h18"/><circle cx="12" cy="12" r="9"/></svg>
          <div class="an-title">Behavior Pipeline</div>
          <div class="an-sub">8 Custom Features<br>Scale + OneHot</div>
        </div>
        <div class="arch-conn">&rarr;</div>
        <div class="arch-node" style="--c:#0891B2; --bg:#ECFEFF;">
          <svg fill="none" stroke="currentColor" stroke-width="2.2" viewBox="0 0 24 24"><polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/></svg>
          <div class="an-title">Balance &amp; Reduce</div>
          <div class="an-sub">SMOTE / Class Weight<br>MI Selection + PCA</div>
        </div>
        <div class="arch-conn">&rarr;</div>
        <div class="arch-node" style="--c:#EA580C; --bg:#FFF7ED;">
          <svg fill="none" stroke="currentColor" stroke-width="2.2" viewBox="0 0 24 24"><rect x="4" y="4" width="16" height="16" rx="2"/><path d="M9 9h6v6H9z"/></svg>
          <div class="an-title">5 ML Classifiers</div>
          <div class="an-sub">GridSearchCV +<br>MLflow Tracking</div>
        </div>
        <div class="arch-conn">&rarr;</div>
        <div class="arch-node" style="--c:#059669; --bg:#ECFDF5;">
          <svg fill="none" stroke="currentColor" stroke-width="2.2" viewBox="0 0 24 24"><path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>
          <div class="an-title">Prediction &amp; Insights</div>
          <div class="an-sub">Joblib Model +<br>Risk Tiers</div>
        </div>
      </div>
    </div>

    <div class="panel">
      <div class="sec-title"><span class="dot" style="background:#6D28D9;"></span> ML &amp; Interpretability Modules</div>
      <div class="ai-grid">
        <div class="ai-tile" style="--c:#1D4ED8;">
          <div class="t-lbl">Champion Classifier</div>
          <div class="t-val">{ev['champion_model']}</div>
          <div class="t-sub">Acc: {cm['test_accuracy']:.3f} &bull; Prec: {cm['test_precision']:.3f}</div>
        </div>
        <div class="ai-tile" style="--c:#059669;">
          <div class="t-lbl">Churn Capture</div>
          <div class="t-val">{cm['test_recall']*100:.1f}% Recall</div>
          <div class="t-sub">F1: {cm['test_f1']:.3f} &bull; AUC: {cm['test_roc_auc']:.3f}</div>
        </div>
        <div class="ai-tile" style="--c:#6D28D9;">
          <div class="t-lbl">Experiment Tracking</div>
          <div class="t-val">{meta['total_mlflow_runs']} MLflow Runs</div>
          <div class="t-sub">4 Stages + SQLite History</div>
        </div>
        <div class="ai-tile" style="--c:#EA580C;">
          <div class="t-lbl">Top Churn Drivers</div>
          <div class="t-val">Contract &amp; Tenure</div>
          <div class="t-sub">Permutation + Log-Odds</div>
        </div>
      </div>
    </div>
  </div>

  <!-- BOTTOM SECTION: TECH STACK + DEVELOPMENT TIMELINE + PROJECT OUTCOMES -->
  <div class="bottom-grid">
    <div class="panel">
      <div class="sec-title"><span class="dot" style="background:#1D4ED8;"></span> Technology Stack</div>
      <div class="badges-wrap">
        <span class="tech-badge">Python 3.12</span>
        <span class="tech-badge">Pandas</span>
        <span class="tech-badge">NumPy</span>
        <span class="tech-badge teal">Matplotlib</span>
        <span class="tech-badge teal">Seaborn</span>
        <span class="tech-badge accent">scikit-learn</span>
        <span class="tech-badge accent">imbalanced-learn</span>
        <span class="tech-badge">MLflow</span>
        <span class="tech-badge teal">Joblib</span>
        <span class="tech-badge">pytest</span>
        <span class="tech-badge">GitHub</span>
      </div>
    </div>

    <div class="panel">
      <div class="sec-title"><span class="dot" style="background:#6D28D9;"></span> Execution Phases</div>
      <div class="timeline-steps">
        <div class="tl-item" style="--c:#1D4ED8;">
          <div class="tl-p">PHASE 1</div>
          <div class="tl-n">Audit &amp; EDA</div>
          <div class="tl-k">Clean + Plots</div>
        </div>
        <div class="tl-item" style="--c:#0891B2;">
          <div class="tl-p">PHASE 2</div>
          <div class="tl-n">Features</div>
          <div class="tl-k">8 Signals + PCA</div>
        </div>
        <div class="tl-item" style="--c:#6D28D9;">
          <div class="tl-p">PHASE 3</div>
          <div class="tl-n">5 Models</div>
          <div class="tl-k">SMOTE + Tuning</div>
        </div>
        <div class="tl-item" style="--c:#059669;">
          <div class="tl-p">PHASE 4</div>
          <div class="tl-n">Evaluate</div>
          <div class="tl-k">MLflow + Insights</div>
        </div>
      </div>
    </div>

    <div class="panel">
      <div class="sec-title"><span class="dot" style="background:#059669;"></span> Project Outcomes (Deliverables)</div>
      <div class="outcomes-grid">
        <div class="out-pill">&#10003; Complete Python ML Project</div>
        <div class="out-pill">&#10003; EDA &amp; Model Reports</div>
        <div class="out-pill">&#10003; 5 Trained Models + Final</div>
        <div class="out-pill">&#10003; MLflow History &amp; Visuals</div>
        <div class="out-pill future">Optional Future Extension: Deploy Final Model via Azure Machine Learning Prediction Endpoint</div>
      </div>
    </div>
  </div>

</div>
</body>
</html>"""

    png_path = INFOGRAPHIC_DIR / "DEPI_Churn_Project_Infographic.png"
    pdf_path = INFOGRAPHIC_DIR / "DEPI_Churn_Project_Infographic.pdf"
    _render_html_to_image(html, png_path, 2560, 1440, pdf_path=pdf_path)
    return png_path, pdf_path


def main() -> None:
    ctx = _load_metrics_context()
    arch = generate_architecture_diagram(ctx)
    print(f"Generated Architecture Diagram: {arch}")
    readme = generate_readme(ctx)
    print(f"Generated README: {readme}")
    pptx_path = generate_presentation(ctx)
    print(f"Generated Presentation: {pptx_path}")
    png_path, pdf_path = generate_infographic(ctx)
    print(f"Generated Infographic: {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()
