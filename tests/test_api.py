"""FastAPI endpoints (SQLite session factory injected; predictor is the real trained model)."""
import pytest
from fastapi.testclient import TestClient

from backend.main import app

VALID = {
    "customerID": "NEW-0001", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 3, "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 75.5, "TotalCharges": 226.5}


@pytest.fixture()
def client(sqlite_factory, clean_df):
    factory, engine = sqlite_factory
    from database.crud import load_customers
    with factory() as s:
        load_customers(s, clean_df.head(20))
    app.state.session_factory = factory
    app.state.engine = engine
    with TestClient(app) as c:
        yield c
    app.state.session_factory = None
    app.state.engine = None


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200 and "Churn" in r.json()["application"]


def test_health_reports_backend_model_and_database(client):
    body = client.get("/health").json()
    assert body["backend"] == "up" and body["model_loaded"] and body["database"] == "up" and body["status"] == "ok"


def test_predict_returns_valid_result_and_saves_history(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200, r.text
    b = r.json()
    assert 0 <= b["churn_probability"] <= 1 and b["churn_probability"] + b["retention_probability"] == pytest.approx(1)
    assert b["risk_category"] in ("Low", "Medium", "High") and b["saved"] and b["prediction_id"] == 1
    hist = client.get("/predictions").json()
    assert hist["count"] == 1 and hist["items"][0]["model_name"] == b["model_name"]
    assert hist["items"][0]["customer_id"] is None  # NEW-0001 is not in the customers table


def test_predict_for_known_customer_links_history(client, clean_df):
    row = clean_df.iloc[0]
    payload = {k: (int(row[k]) if k in ("SeniorCitizen", "tenure") else row[k])
               for k in VALID if k in row.index}
    payload["TotalCharges"] = float(row["TotalCharges"]); payload["MonthlyCharges"] = float(row["MonthlyCharges"])
    assert client.post("/predict", json=payload).status_code == 200
    assert client.get("/predictions", params={"customer_id": row["customerID"]}).json()["count"] == 1


def test_predict_without_total_charges_is_accepted(client):
    payload = {k: v for k, v in VALID.items() if k != "TotalCharges"}
    assert client.post("/predict", json=payload).status_code == 200


@pytest.mark.parametrize("change", [
    {"Contract": "Weekly"}, {"tenure": -1}, {"MonthlyCharges": -5}, {"gender": "Other"}, {"SeniorCitizen": 2},
    {"PhoneService": "No"},                       # inconsistent with MultipleLines = "No"
    {"InternetService": "No"},                    # add-ons must be 'No internet service'
    {"unexpected": 1},
])
def test_predict_rejects_invalid_input(client, change):
    assert client.post("/predict", json={**VALID, **change}).status_code == 422


def test_predict_rejects_missing_field(client):
    payload = {k: v for k, v in VALID.items() if k != "Contract"}
    assert client.post("/predict", json=payload).status_code == 422


def test_customers_endpoint_with_filters_and_pagination(client):
    body = client.get("/customers", params={"limit": 5}).json()
    assert body["count"] == 5 and body["total"] == 20
    assert client.get("/customers", params={"limit": 0}).status_code == 422
    one = client.get("/customers", params={"customer_id": body["items"][0]["customer_id"]}).json()
    assert one["count"] >= 1


def test_metrics_endpoint_falls_back_to_report_file(client):
    body = client.get("/metrics").json()
    assert body["source"] == "reports/metrics.json" and len(body["items"]) == 4


def test_metrics_endpoint_uses_database_when_populated(client):
    from src.evaluate import load_metrics
    from database.crud import replace_model_metrics
    with app.state.session_factory() as s:
        replace_model_metrics(s, load_metrics())
    body = client.get("/metrics").json()
    assert body["source"] == "database" and len(body["items"]) == 4


def test_prediction_still_returned_when_database_is_down(client):
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy import create_engine
    bad = sessionmaker(bind=create_engine("sqlite://"))   # empty DB without tables -> insert fails
    app.state.session_factory = bad
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200 and r.json()["saved"] is False and r.json()["warning"]


def test_predict_503_when_model_missing(client):
    saved = app.state.predictor
    app.state.predictor = None
    try:
        assert client.post("/predict", json=VALID).status_code == 503
    finally:
        app.state.predictor = saved
