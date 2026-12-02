"""Central project configuration (paths, constants, thresholds, database settings)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

# ----------------------------------------------------------------------------- paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "uploaded_dataset.csv"
PROCESSED_DIR = DATA_DIR / "processed"
CLEAN_DATA_PATH = PROCESSED_DIR / "telco_churn_clean.csv"
TRAIN_DATA_PATH = PROCESSED_DIR / "train.csv"
TEST_DATA_PATH = PROCESSED_DIR / "test.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_PATH = REPORTS_DIR / "metrics.json"
CURVES_PATH = REPORTS_DIR / "curves.json"
TRAINING_SUMMARY_PATH = MODELS_DIR / "training_summary.json"
SELECTED_MODEL_PATH = MODELS_DIR / "selected_model.json"
THRESHOLDS_PATH = MODELS_DIR / "thresholds.json"

# ----------------------------------------------------------------------------- dataset schema
ID_COL = "customerID"
TARGET = "Churn"
RAW_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "Churn",
]
FEATURE_COLUMNS = [c for c in RAW_COLUMNS if c not in (ID_COL, TARGET)]
ADDON_COLUMNS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
RAW_NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
RAW_CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", *ADDON_COLUMNS, "Contract", "PaperlessBilling", "PaymentMethod",
]
ALLOWED_VALUES = {
    "gender": ["Female", "Male"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    **{c: ["Yes", "No", "No internet service"] for c in ADDON_COLUMNS},
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    ],
}

# ----------------------------------------------------------------------------- modelling
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
CV_REPEATS = 3
MODEL_NAMES = ["logistic_regression", "decision_tree", "random_forest", "xgboost"]
DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}
# Number of RandomizedSearchCV candidates per model (CPU-friendly).
SEARCH_ITERATIONS = {
    "logistic_regression": 30,
    "decision_tree": 40,
    "random_forest": 25,
    "xgboost": 40,
}
SEARCH_SCORING = "average_precision"  # PR-AUC: churn is the minority class
SELECTION_TOLERANCE = 0.005           # CV PR-AUC gap treated as a tie in model selection
LEARNING_CURVE_SIZES = [0.2, 0.4, 0.6, 0.8, 1.0]


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


# Operational (not business-validated) thresholds. Override via .env.
CLASSIFICATION_THRESHOLD = _float_env("CLASSIFICATION_THRESHOLD", 0.50)
RISK_LOW_THRESHOLD = _float_env("RISK_LOW_THRESHOLD", 0.30)
RISK_HIGH_THRESHOLD = _float_env("RISK_HIGH_THRESHOLD", 0.70)

# ----------------------------------------------------------------------------- database / api
DATABASE_URL = os.getenv("DATABASE_URL", "")  # optional full SQLAlchemy URL (overrides parts)
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "3306"))
DB_USER = os.getenv("DB_USER", "")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")
DB_NAME = os.getenv("DB_NAME", "customer_churn_db")
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
