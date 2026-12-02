"""Feature engineering and the sklearn preprocessing pipeline.

Engineering is stateless (pure row-wise functions), so it cannot leak information from the
test set; scaling and one-hot encoding are fitted inside the Pipeline on training folds only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config

TENURE_BINS = [-1, 12, 24, 48, np.inf]
TENURE_LABELS = ["0-12", "13-24", "25-48", "49+"]

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "num_services"]
CATEGORICAL_FEATURES = [*config.RAW_CATEGORICAL, "tenure_group"]
BINARY_FEATURES = ["SeniorCitizen", "has_internet", "has_multiple_lines", "is_autopay"]
ENGINEERED_FEATURES = ["tenure_group", "num_services", "has_internet", "has_multiple_lines", "is_autopay"]


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add derived columns to a raw-feature frame.

    * tenure_group      - 0-12 / 13-24 / 25-48 / 49+ months
    * num_services      - phone + internet + number of subscribed add-on services (0-8)
    * has_internet      - 1 if any internet service
    * has_multiple_lines- 1 if MultipleLines == Yes
    * is_autopay        - 1 if the payment method is automatic
    """
    X = X.copy()
    X["tenure_group"] = pd.cut(X["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS).astype(str)
    addons = (X[config.ADDON_COLUMNS] == "Yes").sum(axis=1)
    X["has_internet"] = (X["InternetService"] != "No").astype(int)
    X["num_services"] = (X["PhoneService"] == "Yes").astype(int) + X["has_internet"] + addons
    X["has_multiple_lines"] = (X["MultipleLines"] == "Yes").astype(int)
    X["is_autopay"] = X["PaymentMethod"].str.contains("automatic", case=False).astype(int)
    return X


def build_preprocessor() -> ColumnTransformer:
    """Scale numeric, one-hot encode categorical, pass binary flags through."""
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False),
             CATEGORICAL_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    pre.set_output(transform="pandas")
    return pre


def build_pipeline(model: BaseEstimator) -> Pipeline:
    """Full pipeline: raw features -> engineering -> preprocessing -> classifier."""
    return Pipeline([
        ("engineer", FunctionTransformer(add_engineered_features, validate=False)),
        ("preprocess", build_preprocessor()),
        ("model", model),
    ])


def build_xgboost_pipeline(model: BaseEstimator) -> Pipeline:
    """Keep preprocessing inside the early-stopping estimator's training-fold split."""
    return Pipeline([
        ("engineer", FunctionTransformer(add_engineered_features, validate=False)),
        ("model", model),
    ])


def transform_features(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Apply every step except the classifier (used for SHAP)."""
    transformed = pipeline[:-1].transform(X)
    model = pipeline.named_steps["model"]
    if hasattr(model, "transform_features"):
        return model.transform_features(transformed)
    return transformed
