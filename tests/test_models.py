"""All four models: predictions, probabilities, serialization, training, metrics integrity and SHAP."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src import config
from src.evaluate import compute_metrics, select_model
from src.explainability import ChurnExplainer
from src.predict import ChurnPredictor, risk_category
from src.train import load_model, train_all


@pytest.mark.parametrize("name", config.MODEL_NAMES)
def test_each_model_predicts_valid_probabilities(name, test_xy):
    X, _ = test_xy
    pipe = load_model(name)
    proba = pipe.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.all((proba >= 0) & (proba <= 1)) and np.allclose(proba.sum(axis=1), 1)
    assert set(pipe.predict(X)) <= {0, 1}


def test_exactly_four_models_are_trained():
    summary = json.loads(config.TRAINING_SUMMARY_PATH.read_text())
    assert list(summary["models"]) == config.MODEL_NAMES
    assert summary["cv_protocol"] == {
        "splitter": "RepeatedStratifiedKFold",
        "n_splits": 5,
        "n_repeats": 3,
        "random_state": 42,
    }
    assert json.loads(config.THRESHOLDS_PATH.read_text()).keys() == summary["models"].keys()


def test_xgboost_early_stopping_uses_training_fold_validation_only():
    summary = json.loads(config.TRAINING_SUMMARY_PATH.read_text())
    stopping = summary["models"]["xgboost"]["early_stopping"]
    assert stopping["enabled"] is True
    assert stopping["eval_metric"] == "aucpr"
    assert "training fold only" in stopping["validation_source"]
    assert load_model("xgboost").named_steps["model"].__class__.__module__ == "src.estimators"


@pytest.mark.parametrize("name", config.MODEL_NAMES)
def test_model_serialization_roundtrip(name, tmp_path, test_xy):
    X, _ = test_xy
    pipe = load_model(name)
    joblib.dump(pipe, tmp_path / "m.joblib")
    again = joblib.load(tmp_path / "m.joblib")
    np.testing.assert_allclose(pipe.predict_proba(X.head(50)), again.predict_proba(X.head(50)))


def test_reported_metrics_match_fresh_recomputation(test_xy):
    """Metrics file must be genuine: recompute from the saved model and compare."""
    X, y = test_xy
    stored = json.loads(config.METRICS_PATH.read_text())
    for name in config.MODEL_NAMES:
        fresh = compute_metrics(
            y, load_model(name).predict_proba(X)[:, 1], stored["models"][name]["threshold"]
        )
        for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
            assert fresh[k] == pytest.approx(stored["models"][name]["test"][k], abs=1e-9)


def test_selection_uses_cv_only_and_matches_stored_choice():
    stored = json.loads(config.METRICS_PATH.read_text())
    chosen, _ = select_model(stored["models"])
    assert chosen == stored["selected_model"]
    assert json.loads(config.SELECTED_MODEL_PATH.read_text())["selected_model"] == chosen


def test_training_pipeline_end_to_end_small(tmp_path, clean_df):
    """Quick run of training (1 candidate, 2x3 repeated folds, 900 rows) in a temp folder."""
    sample = clean_df.sample(900, random_state=1)
    summary = train_all(
        models_dir=tmp_path,
        reports_dir=tmp_path / "reports",
        n_iter=1,
        cv_folds=2,
        df=sample,
        save_split=False,
    )
    assert set(summary["models"]) == set(config.MODEL_NAMES)
    assert summary["cv_protocol"]["splitter"] == "RepeatedStratifiedKFold"
    assert summary["cv_protocol"]["n_repeats"] == config.CV_REPEATS
    oof = pd.read_csv(tmp_path / "reports" / "oof_training_predictions.csv")
    assert len(oof) == summary["n_train"] and "actual_churn" in oof
    for name in config.MODEL_NAMES:
        assert (tmp_path / f"{name}.joblib").exists()
        assert summary["models"][name]["training_time_seconds"] > 0
        assert 0 <= summary["models"][name]["cv"]["pr_auc"]["mean"] <= 1
        assert 0 <= summary["models"][name]["threshold"] <= 1


def test_predictor_output_structure(predictor, sample_customer):
    out = predictor.predict_one(sample_customer)
    assert out["predicted_churn"] in ("Yes", "No")
    assert 0 <= out["churn_probability"] <= 1
    assert out["churn_probability"] + out["retention_probability"] == pytest.approx(1)
    assert out["risk_category"] in ("Low", "Medium", "High")
    assert out["customer_id"] == sample_customer["customerID"]
    assert out["contributing_factors"] and out["retention_suggestions"]


@pytest.mark.parametrize("p,expected", [(0.0, "Low"), (0.299, "Low"), (0.30, "Medium"), (0.699, "Medium"),
                                        (0.70, "High"), (1.0, "High")])
def test_risk_categories(p, expected):
    assert risk_category(p) == expected


def test_risk_thresholds_configurable_and_validated():
    assert risk_category(0.5, low=0.6, high=0.9) == "Low"
    with pytest.raises(ValueError):
        risk_category(1.2)
    with pytest.raises(ValueError):
        risk_category(0.5, low=0.8, high=0.2)


def test_predictor_class_follows_threshold(sample_customer):
    always_yes = ChurnPredictor(threshold=0.0)
    never_yes = ChurnPredictor(threshold=1.01)
    assert always_yes.predict_one(sample_customer, explain=False)["predicted_churn"] == "Yes"
    assert never_yes.predict_one(sample_customer, explain=False)["predicted_churn"] == "No"


def test_predictor_loads_its_model_specific_threshold():
    thresholds = json.loads(config.THRESHOLDS_PATH.read_text())
    for name in config.MODEL_NAMES:
        predictor = ChurnPredictor(model_name=name)
        assert predictor.threshold == pytest.approx(thresholds[name])


@pytest.mark.parametrize("name", config.MODEL_NAMES)
def test_shap_works_for_every_model(name, test_xy):
    X, _ = test_xy
    ex = ChurnExplainer(load_model(name), name, background_size=50)
    values, Xt = ex.shap_values(X.head(10))
    assert values.shape == Xt.shape
    local = ex.explain_customer(X.head(1))
    assert {"feature", "shap_value", "direction"} <= set(local.columns)


def test_shap_additivity_for_selected_model(predictor, test_xy):
    """base value + sum(SHAP) reproduces the model output (probability for RF, log-odds for LR/XGB)."""
    X, _ = test_xy
    ex = predictor.explainer
    values, _ = ex.shap_values(X.head(5))
    total = ex.base_value() + values.sum(axis=1)
    proba = predictor.predict_proba(X.head(5)).to_numpy()
    expected = proba if ex.unit == "probability" else np.log(proba / (1 - proba))
    np.testing.assert_allclose(total, expected, atol=1e-3)


def test_top_factors_have_expected_signs(predictor, sample_customer):
    import pandas as pd
    f = predictor.explainer.top_factors(pd.DataFrame([sample_customer]), n=3)
    assert all(x["shap_value"] > 0 for x in f["increase_risk"])
    assert all(x["shap_value"] < 0 for x in f["decrease_risk"])
