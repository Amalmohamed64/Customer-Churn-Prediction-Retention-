"""Model training, imbalance handling, feature/PCA experiments, tuning, and MLflow tracking."""

from __future__ import annotations

import inspect
import json
import warnings
from functools import partial
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CV_FOLDS,
    FIGURES_DIR,
    FINAL_MODEL_PATH,
    ID_COL,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_HISTORY_CSV_PATH,
    MLFLOW_TRACKING_URI,
    MLRUNS_DIR,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    PALETTE,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
    ensure_directories,
)
from src.features import build_preprocessor_steps

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

MODEL_FILE_SLUGS = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "KNN": "knn.joblib",
    "SVM": "svm.joblib",
    "Gradient Boosting": "gradient_boosting.joblib",
}


def deterministic_mutual_info(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Deterministic Mutual Information scorer for SelectKBest."""
    return mutual_info_classif(X, y, random_state=RANDOM_STATE)


def setup_mlflow() -> str:
    """Configure MLflow SQLite backend and local artifact store."""
    ensure_directories()
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    existing = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
    if existing is None:
        exp_id = mlflow.create_experiment(
            name=MLFLOW_EXPERIMENT_NAME,
            artifact_location=MLRUNS_DIR.resolve().as_uri(),
        )
    else:
        exp_id = existing.experiment_id
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    return exp_id


def _log_sklearn_model_compat(model: Any) -> None:
    """Log scikit-learn/imblearn pipeline across MLflow 2.x and 3.x signatures."""
    sig = inspect.signature(mlflow.sklearn.log_model)
    kwargs: dict[str, Any] = {}
    if "serialization_format" in sig.parameters:
        kwargs["serialization_format"] = "cloudpickle"
    if "name" in sig.parameters:
        mlflow.sklearn.log_model(model, name="model", **kwargs)
    else:
        mlflow.sklearn.log_model(model, artifact_path="model", **kwargs)


def compute_classification_metrics(
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_f1_mean: float | None = None,
    cv_f1_std: float | None = None,
) -> dict[str, float]:
    """Compute Train & Test classification metrics plus overfitting gap."""
    y_train_pred = estimator.predict(X_train)
    y_test_pred = estimator.predict(X_test)
    y_test_prob = (
        estimator.predict_proba(X_test)[:, 1]
        if hasattr(estimator, "predict_proba")
        else estimator.decision_function(X_test)
    )

    train_f1 = float(f1_score(y_train, y_train_pred, zero_division=0))
    test_f1 = float(f1_score(y_test, y_test_pred, zero_division=0))

    metrics = {
        "train_precision": round(float(precision_score(y_train, y_train_pred, zero_division=0)), 4),
        "train_recall": round(float(recall_score(y_train, y_train_pred, zero_division=0)), 4),
        "train_f1": round(train_f1, 4),
        "train_accuracy": round(float(accuracy_score(y_train, y_train_pred)), 4),
        "test_precision": round(float(precision_score(y_test, y_test_pred, zero_division=0)), 4),
        "test_recall": round(float(recall_score(y_test, y_test_pred, zero_division=0)), 4),
        "test_f1": round(test_f1, 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_test_pred)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, y_test_prob)), 4),
        "f1_overfit_gap": round(train_f1 - test_f1, 4),
    }
    if cv_f1_mean is not None:
        metrics["cv_f1_mean"] = round(float(cv_f1_mean), 4)
    if cv_f1_std is not None:
        metrics["cv_f1_std"] = round(float(cv_f1_std), 4)
    return metrics


def _log_run_to_mlflow(
    run_name: str,
    model: Any,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str],
    log_model_artifact: bool = False,
) -> str:
    """Record a single experiment run in MLflow and return run_id."""
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(tags)
        clean_params = {k: str(v) for k, v in params.items()}
        mlflow.log_params(clean_params)
        mlflow.log_metrics(metrics)
        if log_model_artifact:
            _log_sklearn_model_compat(model)
        return run.info.run_id


def _fast_cv_f1(pipe: Any, model_name: str, X_train: pd.DataFrame, y_train: pd.Series, cv: StratifiedKFold) -> tuple[float, float]:
    """Compute 5-fold CV F1 without internal 5-fold Platt scaling overhead on SVM."""
    if model_name == "SVM":
        from sklearn.base import clone
        cv_pipe = clone(pipe)
        cv_pipe.set_params(clf__probability=False)
        scores = cross_val_score(cv_pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=1)
    else:
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=1)
    return float(scores.mean()), float(scores.std())


def _build_base_models() -> dict[str, Any]:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(probability=True, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def _plot_imbalance_comparison(records: list[dict[str, Any]]) -> None:
    """Plot Baseline vs Class Imbalance Handling strategies across all 5 models."""
    df_imb = pd.DataFrame(records)
    models = list(MODEL_FILE_SLUGS.keys())
    strategies = ["Baseline (None)", "SMOTE (Train Folds)", "Class Weight Balanced"]
    strategy_colors = {
        "Baseline (None)": PALETTE["slate"],
        "SMOTE (Train Folds)": PALETTE["cyan"],
        "Class Weight Balanced": PALETTE["orange"],
    }

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    x = np.arange(len(models))
    width = 0.25

    for metric_col, ax, title in [
        ("test_recall", axes[0], "Impact of Imbalance Handling on Churn Recall"),
        ("test_f1", axes[1], "Impact of Imbalance Handling on Churn F1-Score"),
    ]:
        for idx, strat in enumerate(strategies):
            vals = []
            for m in models:
                sub = df_imb[(df_imb["model_name"] == m) & (df_imb["strategy"] == strat)]
                vals.append(float(sub[metric_col].iloc[0]) if not sub.empty else np.nan)
            offset = (idx - 1) * width
            bars = ax.bar(x + offset, vals, width=width, label=strat, color=strategy_colors[strat])
            for bar, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        v + 0.012,
                        f"{v:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        fontweight="bold",
                    )

        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha="right")
        ax.set_ylim(0, 1.0)
        ax.set_ylabel(metric_col.replace("test_", "").replace("_", " ").title())
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "Class Imbalance Mitigation Experiment (26.5% Minority Churn Class)",
        fontsize=14,
        fontweight="bold",
        color=PALETTE["deep_blue"],
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_imbalance_strategy_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_modeling_experiments(clean_df: pd.DataFrame) -> dict[str, Any]:
    """Execute Stages 1-4 experiments, log to MLflow, and save tuned & champion models."""
    ensure_directories()
    setup_mlflow()

    feature_df = clean_df.drop(columns=[c for c in [ID_COL, TARGET_COL] if c in clean_df.columns])
    target_s = clean_df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        feature_df,
        target_s,
        test_size=TEST_SIZE,
        stratify=target_s,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    experiment_records: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # STAGE 1: Baseline Models (No Imbalance Handling, No Dim Reduction)
    # ------------------------------------------------------------------
    baseline_models: dict[str, Pipeline] = {}
    imbalance_plot_records: list[dict[str, Any]] = []

    for model_name, clf in _build_base_models().items():
        pipe = Pipeline([*build_preprocessor_steps(), ("clf", clf)])
        cv_mean, cv_std = _fast_cv_f1(pipe, model_name, X_train, y_train, cv)
        pipe.fit(X_train, y_train)
        metrics = compute_classification_metrics(
            pipe, X_train, y_train, X_test, y_test,
            cv_f1_mean=cv_mean,
            cv_f1_std=cv_std,
        )
        run_id = _log_run_to_mlflow(
            run_name=f"Baseline_{model_name}",
            model=pipe,
            params={"model_name": model_name, "stage": "Stage 1 - Baseline", "imbalance_strategy": "None", "dim_reduction": "None"},
            metrics=metrics,
            tags={"stage": "baseline", "model": model_name},
        )
        baseline_models[model_name] = pipe
        rec = {"run_id": run_id, "stage": "Stage 1 - Baseline", "model_name": model_name, "strategy": "Baseline (None)", "dim_reduction": "None", **metrics}
        experiment_records.append(rec)
        imbalance_plot_records.append(rec)

    # ------------------------------------------------------------------
    # STAGE 2: Class Imbalance Handling (SMOTE inside folds & class_weight)
    # ------------------------------------------------------------------
    for model_name, clf in _build_base_models().items():
        smote_pipe = ImbPipeline([
            *build_preprocessor_steps(),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clf", clf),
        ])
        cv_mean, cv_std = _fast_cv_f1(smote_pipe, model_name, X_train, y_train, cv)
        smote_pipe.fit(X_train, y_train)
        metrics = compute_classification_metrics(
            smote_pipe, X_train, y_train, X_test, y_test,
            cv_f1_mean=cv_mean,
            cv_f1_std=cv_std,
        )
        run_id = _log_run_to_mlflow(
            run_name=f"SMOTE_{model_name}",
            model=smote_pipe,
            params={"model_name": model_name, "stage": "Stage 2 - Imbalance", "imbalance_strategy": "SMOTE", "dim_reduction": "None"},
            metrics=metrics,
            tags={"stage": "imbalance_smote", "model": model_name},
        )
        rec = {"run_id": run_id, "stage": "Stage 2 - Imbalance", "model_name": model_name, "strategy": "SMOTE (Train Folds)", "dim_reduction": "None", **metrics}
        experiment_records.append(rec)
        imbalance_plot_records.append(rec)

    balanced_clfs = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=RANDOM_STATE),
        "SVM": SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE),
    }
    for model_name, clf in balanced_clfs.items():
        bal_pipe = Pipeline([*build_preprocessor_steps(), ("clf", clf)])
        cv_mean, cv_std = _fast_cv_f1(bal_pipe, model_name, X_train, y_train, cv)
        bal_pipe.fit(X_train, y_train)
        metrics = compute_classification_metrics(
            bal_pipe, X_train, y_train, X_test, y_test,
            cv_f1_mean=cv_mean,
            cv_f1_std=cv_std,
        )
        run_id = _log_run_to_mlflow(
            run_name=f"ClassWeight_{model_name}",
            model=bal_pipe,
            params={"model_name": model_name, "stage": "Stage 2 - Imbalance", "imbalance_strategy": "class_weight=balanced", "dim_reduction": "None"},
            metrics=metrics,
            tags={"stage": "imbalance_class_weight", "model": model_name},
        )
        rec = {"run_id": run_id, "stage": "Stage 2 - Imbalance", "model_name": model_name, "strategy": "Class Weight Balanced", "dim_reduction": "None", **metrics}
        experiment_records.append(rec)
        imbalance_plot_records.append(rec)

    _plot_imbalance_comparison(imbalance_plot_records)

    # ------------------------------------------------------------------
    # STAGE 3: Feature Selection (SelectKBest MI) & PCA (95% Variance)
    # ------------------------------------------------------------------
    for model_name, clf in _build_base_models().items():
        fs_pipe = Pipeline([
            *build_preprocessor_steps(),
            ("select", SelectKBest(score_func=deterministic_mutual_info, k=18)),
            ("clf", clf),
        ])
        cv_mean, cv_std = _fast_cv_f1(fs_pipe, model_name, X_train, y_train, cv)
        fs_pipe.fit(X_train, y_train)
        metrics = compute_classification_metrics(
            fs_pipe, X_train, y_train, X_test, y_test,
            cv_f1_mean=cv_mean,
            cv_f1_std=cv_std,
        )
        run_id = _log_run_to_mlflow(
            run_name=f"FeatureSel_K18_{model_name}",
            model=fs_pipe,
            params={"model_name": model_name, "stage": "Stage 3 - Feature Selection", "imbalance_strategy": "None", "dim_reduction": "SelectKBest(MI, k=18)"},
            metrics=metrics,
            tags={"stage": "feature_selection", "model": model_name},
        )
        experiment_records.append({"run_id": run_id, "stage": "Stage 3 - Feature Selection", "model_name": model_name, "strategy": "SelectKBest (k=18)", "dim_reduction": "SelectKBest(k=18)", **metrics})

    pca_clfs = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=21),
        "SVM": SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE),
    }
    for model_name, clf in pca_clfs.items():
        pca_pipe = Pipeline([
            *build_preprocessor_steps(),
            ("pca", PCA(n_components=0.95, random_state=RANDOM_STATE)),
            ("clf", clf),
        ])
        cv_mean, cv_std = _fast_cv_f1(pca_pipe, model_name, X_train, y_train, cv)
        pca_pipe.fit(X_train, y_train)
        n_pcs = int(pca_pipe.named_steps["pca"].n_components_)
        metrics = compute_classification_metrics(
            pca_pipe, X_train, y_train, X_test, y_test,
            cv_f1_mean=cv_mean,
            cv_f1_std=cv_std,
        )
        run_id = _log_run_to_mlflow(
            run_name=f"PCA95_{model_name}",
            model=pca_pipe,
            params={"model_name": model_name, "stage": "Stage 3 - PCA", "imbalance_strategy": "Balanced/Std", "dim_reduction": f"PCA(95% var, {n_pcs} PCs)"},
            metrics=metrics,
            tags={"stage": "pca", "model": model_name},
        )
        experiment_records.append({"run_id": run_id, "stage": "Stage 3 - PCA", "model_name": model_name, "strategy": f"PCA 95% ({n_pcs} PCs)", "dim_reduction": f"PCA({n_pcs})", **metrics})

    # ------------------------------------------------------------------
    # STAGE 4: Hyperparameter Tuning & Champion Selection (All 5 Models)
    # ------------------------------------------------------------------
    tuning_configs: dict[str, tuple[Any, dict[str, list[Any]]]] = {
        "Logistic Regression": (
            ImbPipeline([
                *build_preprocessor_steps(),
                ("sampler", "passthrough"),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]),
            {
                "sampler": ["passthrough", SMOTE(random_state=RANDOM_STATE)],
                "clf__C": [0.05, 0.1, 1.0, 5.0],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "Decision Tree": (
            ImbPipeline([
                *build_preprocessor_steps(),
                ("sampler", "passthrough"),
                ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE)),
            ]),
            {
                "sampler": ["passthrough"],
                "clf__max_depth": [4, 5, 6, 8],
                "clf__min_samples_leaf": [15, 30, 50],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "KNN": (
            ImbPipeline([
                *build_preprocessor_steps(),
                ("sampler", "passthrough"),
                ("clf", KNeighborsClassifier()),
            ]),
            {
                "sampler": ["passthrough", SMOTE(random_state=RANDOM_STATE)],
                "clf__n_neighbors": [11, 21, 31],
                "clf__weights": ["uniform", "distance"],
            },
        ),
        "SVM": (
            ImbPipeline([
                *build_preprocessor_steps(),
                ("sampler", "passthrough"),
                # Fit with probability=False during grid search for speed; refit winner with probability=True
                ("clf", SVC(probability=False, random_state=RANDOM_STATE)),
            ]),
            {
                "sampler": ["passthrough"],
                "clf__C": [0.5, 1.0, 2.0],
                "clf__kernel": ["rbf", "linear"],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "Gradient Boosting": (
            ImbPipeline([
                *build_preprocessor_steps(),
                ("sampler", "passthrough"),
                ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE)),
            ]),
            {
                "sampler": ["passthrough", SMOTE(random_state=RANDOM_STATE)],
                "clf__n_estimators": [100, 180],
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_depth": [3, 4],
                "clf__subsample": [0.85],
            },
        ),
    }

    tuned_models: dict[str, Any] = {}
    tuned_results: list[dict[str, Any]] = []

    for model_name, (pipe_template, param_grid) in tuning_configs.items():
        print(f"      [Stage 4 Tuning] {model_name}...", flush=True)
        grid = GridSearchCV(
            estimator=pipe_template,
            param_grid=param_grid,
            scoring="f1",
            cv=cv,
            n_jobs=1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        best_pipe = grid.best_estimator_
        if model_name == "SVM":
            # Enable calibrated probabilities on the winning SVM configuration
            best_pipe.set_params(clf__probability=True)
            best_pipe.fit(X_train, y_train)
        best_idx = int(grid.best_index_)
        cv_mean = float(grid.cv_results_["mean_test_score"][best_idx])
        cv_std = float(grid.cv_results_["std_test_score"][best_idx])

        metrics = compute_classification_metrics(
            best_pipe, X_train, y_train, X_test, y_test,
            cv_f1_mean=cv_mean,
            cv_f1_std=cv_std,
        )

        best_params_readable = {
            k: ("SMOTE" if isinstance(v, SMOTE) else v)
            for k, v in grid.best_params_.items()
        }
        run_id = _log_run_to_mlflow(
            run_name=f"Tuned_{model_name}",
            model=best_pipe,
            params={
                "model_name": model_name,
                "stage": "Stage 4 - Tuned",
                "imbalance_strategy": str(best_params_readable.get("sampler", "passthrough")),
                "dim_reduction": "None",
                **best_params_readable,
            },
            metrics=metrics,
            tags={"stage": "tuned", "model": model_name},
            log_model_artifact=True,
        )

        # Persist individual tuned model
        model_path = MODELS_DIR / MODEL_FILE_SLUGS[model_name]
        joblib.dump(best_pipe, model_path)

        tuned_models[model_name] = best_pipe
        tuned_rec = {
            "run_id": run_id,
            "stage": "Stage 4 - Tuned",
            "model_name": model_name,
            "strategy": "Tuned (Stratified 5-Fold CV)",
            "dim_reduction": "None",
            "best_params": best_params_readable,
            "model_path": str(model_path.relative_to(MODELS_DIR.parent)),
            **metrics,
        }
        tuned_results.append(tuned_rec)
        experiment_records.append(
            {k: v for k, v in tuned_rec.items() if k not in ("best_params", "model_path")}
        )

    # Select Champion Model: highest Test F1 among tuned models with controlled overfitting gap
    healthy_candidates = [r for r in tuned_results if r["f1_overfit_gap"] <= 0.12]
    pool = healthy_candidates if healthy_candidates else tuned_results
    champion_record = max(pool, key=lambda r: (r["test_f1"], r["test_roc_auc"], r["cv_f1_mean"]))
    champion_name = champion_record["model_name"]
    champion_pipeline = tuned_models[champion_name]

    joblib.dump(champion_pipeline, FINAL_MODEL_PATH)

    # Export complete MLflow run history to CSV
    exp_df = pd.DataFrame(experiment_records).sort_values("test_f1", ascending=False, ignore_index=True)
    exp_df.to_csv(MLFLOW_HISTORY_CSV_PATH, index=False)

    metadata = {
        "champion_model": champion_name,
        "champion_metrics": {
            "test_precision": champion_record["test_precision"],
            "test_recall": champion_record["test_recall"],
            "test_f1": champion_record["test_f1"],
            "test_accuracy": champion_record["test_accuracy"],
            "test_roc_auc": champion_record["test_roc_auc"],
            "cv_f1_mean": champion_record["cv_f1_mean"],
            "f1_overfit_gap": champion_record["f1_overfit_gap"],
        },
        "champion_best_params": champion_record["best_params"],
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "total_mlflow_runs": int(len(experiment_records)),
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "baseline_models": baseline_models,
        "tuned_models": tuned_models,
        "tuned_results": tuned_results,
        "all_experiments_df": exp_df,
        "champion_name": champion_name,
        "champion_record": champion_record,
        "champion_pipeline": champion_pipeline,
    }
