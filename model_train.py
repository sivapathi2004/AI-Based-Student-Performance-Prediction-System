import os
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from skopt import BayesSearchCV
from skopt.space import Integer, Real
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier
import joblib


BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "student_data.csv"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
PLOTS_DIR = BASE_DIR / "static" / "plots"

FEATURES = [
    "attendance",
    "internal_marks",
    "assignment_scores",
    "study_hours",
    "previous_semester_marks",
]
TARGET = "result"


def _grade_from_score(score: float) -> str:
    if score >= 85:
        return "A"
    if score >= 70:
        return "B"
    if score >= 55:
        return "C"
    if score >= 40:
        return "D"
    return "F"


def generate_synthetic_dataset(rows: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    attendance = rng.integers(50, 101, size=rows)
    internal_marks = rng.integers(10, 51, size=rows)
    assignment_scores = rng.integers(10, 51, size=rows)
    study_hours = rng.integers(1, 41, size=rows)
    previous_semester_marks = rng.integers(35, 101, size=rows)

    # Weighted score with some noise
    raw_score = (
        0.25 * attendance
        + 0.2 * internal_marks
        + 0.2 * assignment_scores
        + 0.15 * study_hours
        + 0.2 * previous_semester_marks
        + rng.normal(0, 6, size=rows)
    )

    result = np.where(raw_score >= 60, "Pass", "Fail")
    grade = [_grade_from_score(score) for score in raw_score]

    data = pd.DataFrame(
        {
            "attendance": attendance,
            "internal_marks": internal_marks,
            "assignment_scores": assignment_scores,
            "study_hours": study_hours,
            "previous_semester_marks": previous_semester_marks,
            "result": result,
            "grade": grade,
        }
    )

    # Introduce some missing values to demonstrate preprocessing
    for col in FEATURES:
        missing_mask = rng.random(rows) < 0.05
        data.loc[missing_mask, col] = np.nan

    return data


def load_or_create_dataset() -> pd.DataFrame:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)

    df = generate_synthetic_dataset()
    df.to_csv(DATA_PATH, index=False)
    return df


def build_preprocessor() -> Pipeline:
    # Median imputation + standard scaling for numeric features
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def train_models():
    df = load_or_create_dataset()

    X = df[FEATURES]
    y = df[TARGET]

    # Encode target labels (Pass/Fail) for modeling
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    preprocessor = build_preprocessor()

    base_xgb = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=4,
    )

    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        random_state=42,
        n_jobs=4,
    )

    xgb_pipeline = Pipeline(steps=[("preprocess", preprocessor), ("model", base_xgb)])
    rf_pipeline = Pipeline(steps=[("preprocess", preprocessor), ("model", rf_model)])

    # Hyperparameter tuning for better accuracy
    search_space = {
        "model__n_estimators": Integer(150, 350),
        "model__max_depth": Integer(3, 6),
        "model__learning_rate": Real(0.03, 0.2, prior="log-uniform"),
        "model__subsample": Real(0.7, 1.0),
        "model__colsample_bytree": Real(0.7, 1.0),
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    tuner = BayesSearchCV(
        xgb_pipeline,
        search_space,
        n_iter=15,
        cv=cv,
        scoring="f1",
        n_jobs=4,
        random_state=42,
    )
    tuner.fit(X_train, y_train)
    xgb_pipeline = tuner.best_estimator_
    rf_pipeline.fit(X_train, y_train)

    xgb_metrics = evaluate_model(xgb_pipeline, X_test, y_test)
    rf_metrics = evaluate_model(rf_pipeline, X_test, y_test)

    return {
        "xgb_pipeline": xgb_pipeline,
        "rf_pipeline": rf_pipeline,
        "xgb_metrics": xgb_metrics,
        "rf_metrics": rf_metrics,
        "label_encoder": label_encoder,
        "dataframe": df,
        "best_params": getattr(tuner, "best_params_", {}),
    }


def evaluate_model(model: Pipeline, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1_score": float(f1_score(y_test, preds, zero_division=0)),
    }


def create_plots(df: pd.DataFrame, xgb_pipeline: Pipeline, metrics: dict):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Target distribution
    plt.figure(figsize=(6, 4))
    df[TARGET].value_counts().plot(kind="bar", color=["#1b9e77", "#d95f02"])
    plt.title("Result Distribution")
    plt.xlabel("Result")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "result_distribution.png")
    plt.close()

    # 2) Feature importance (XGBoost)
    model = xgb_pipeline.named_steps["model"]
    importances = model.feature_importances_
    plt.figure(figsize=(7, 4))
    plt.bar(FEATURES, importances, color="#4c78a8")
    plt.title("XGBoost Feature Importance")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "feature_importance.png")
    plt.close()

    # 3) Model comparison
    xgb_vals = metrics["xgb_metrics"]
    rf_vals = metrics["rf_metrics"]
    labels = ["accuracy", "precision", "recall", "f1_score"]
    xgb_scores = [xgb_vals[k] for k in labels]
    rf_scores = [rf_vals[k] for k in labels]

    x = np.arange(len(labels))
    width = 0.35
    plt.figure(figsize=(7, 4))
    plt.bar(x - width / 2, xgb_scores, width, label="XGBoost", color="#1f77b4")
    plt.bar(x + width / 2, rf_scores, width, label="Random Forest", color="#ff7f0e")
    plt.xticks(x, labels)
    plt.ylim(0, 1)
    plt.title("Model Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "model_comparison.png")
    plt.close()


def save_artifacts(train_output: dict):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(train_output["xgb_pipeline"], MODELS_DIR / "xgb_model.joblib")
    joblib.dump(train_output["rf_pipeline"], MODELS_DIR / "rf_model.joblib")
    joblib.dump(train_output["label_encoder"], MODELS_DIR / "label_encoder.joblib")

    metrics = {
        "xgboost": train_output["xgb_metrics"],
        "random_forest": train_output["rf_metrics"],
        "best_params": train_output.get("best_params", {}),
    }

    with open(REPORTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    metrics_df = pd.DataFrame(metrics).T
    metrics_df.to_csv(REPORTS_DIR / "metrics.csv", index=True)

    create_plots(train_output["dataframe"], train_output["xgb_pipeline"], train_output)


def train_and_save():
    output = train_models()
    save_artifacts(output)
    return output


if __name__ == "__main__":
    train_and_save()
