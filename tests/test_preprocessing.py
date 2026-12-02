"""Feature engineering, preprocessing consistency, leakage and split checks."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src import config
from src.feature_engineering import (ENGINEERED_FEATURES, add_engineered_features, build_pipeline,
                                     transform_features)
from src.preprocessing import clean_inference_frame, prepare_xy


def test_prepare_xy_removes_id_and_target(clean_df):
    X, y = prepare_xy(clean_df)
    assert list(X.columns) == config.FEATURE_COLUMNS
    assert set(y.unique()) == {0, 1} and y.sum() == 1869


def test_engineered_features_values():
    row = pd.DataFrame([{
        "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 5,
        "PhoneService": "Yes", "MultipleLines": "Yes", "InternetService": "DSL", "OnlineSecurity": "Yes",
        "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "Yes", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": 50.0, "TotalCharges": 250.0}])
    out = add_engineered_features(row).iloc[0]
    assert out["tenure_group"] == "0-12" and out["num_services"] == 4  # phone + internet + 2 add-ons
    assert out["has_internet"] == 1 and out["has_multiple_lines"] == 1 and out["is_autopay"] == 1
    assert all(c in add_engineered_features(row).columns for c in ENGINEERED_FEATURES)


def test_tenure_group_boundaries():
    df = pd.DataFrame({"tenure": [0, 12, 13, 24, 25, 48, 49, 72]})
    for c in config.FEATURE_COLUMNS:
        df[c] = df.get(c, "No")
    df["PaymentMethod"] = "Mailed check"; df["InternetService"] = "No"; df["PhoneService"] = "No"; df["MultipleLines"] = "No phone service"
    assert add_engineered_features(df)["tenure_group"].tolist() == ["0-12", "0-12", "13-24", "13-24", "25-48", "25-48", "49+", "49+"]


def test_feature_order_is_identical_between_training_and_inference(split, predictor):
    train_df, test_df = split
    X_tr, _ = prepare_xy(train_df)
    names_train = list(transform_features(predictor.pipeline, X_tr.head(5)).columns)
    X_te, _ = prepare_xy(test_df)
    shuffled = X_te.head(5)[list(reversed(config.FEATURE_COLUMNS))]
    names_infer = list(transform_features(predictor.pipeline, clean_inference_frame(shuffled)).columns)
    assert names_train == names_infer


def test_column_order_of_input_does_not_change_prediction(test_xy, predictor):
    X, _ = test_xy
    a = predictor.predict_proba(X.head(20))
    b = predictor.predict_proba(X.head(20)[list(reversed(config.FEATURE_COLUMNS))])
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy())


def test_scaler_is_fitted_on_training_data_only(split):
    train_df, test_df = split
    X_tr, y_tr = prepare_xy(train_df)
    pipe = build_pipeline(LogisticRegression(max_iter=500)).fit(X_tr, y_tr)
    scaler = pipe.named_steps["preprocess"].named_transformers_["num"]
    assert scaler.mean_[0] == pytest.approx(train_df["tenure"].mean())
    assert scaler.mean_[0] != pytest.approx(pd.concat([train_df, test_df])["tenure"].mean())


def test_unknown_category_does_not_crash(test_xy, predictor):
    X, _ = test_xy
    row = X.head(1).copy()
    row["PaymentMethod"] = "Cryptocurrency"
    p = predictor.predict_proba(row)
    assert 0 <= p.iloc[0] <= 1


def test_missing_total_charges_filled_for_inference(test_xy):
    X, _ = test_xy
    row = X.head(1).copy()
    row["TotalCharges"] = np.nan
    assert clean_inference_frame(row)["TotalCharges"].notna().all()


def test_train_test_split_disjoint_stratified_complete(split, clean_df):
    train_df, test_df = split
    assert set(train_df.customerID).isdisjoint(test_df.customerID)
    assert len(train_df) + len(test_df) == len(clean_df)
    assert abs((train_df.Churn == "Yes").mean() - (test_df.Churn == "Yes").mean()) < 0.005
