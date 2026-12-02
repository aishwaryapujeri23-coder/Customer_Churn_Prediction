"""Smoke tests: every Streamlit page renders without exceptions (backend absent -> local fallback)."""
import pytest
from streamlit.testing.v1 import AppTest

PAGES = ["Overview Dashboard", "Customer Analysis", "Churn Prediction", "Model Performance",
         "Explainable AI", "Prediction History"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page, monkeypatch):
    monkeypatch.setattr("src.config.API_URL", "http://127.0.0.1:9")   # unreachable on purpose
    at = AppTest.from_file("frontend/app.py", default_timeout=90).run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]


def test_prediction_button_uses_local_fallback(monkeypatch):
    monkeypatch.setattr("src.config.API_URL", "http://127.0.0.1:9")
    at = AppTest.from_file("frontend/app.py", default_timeout=90).run()
    at.sidebar.radio[0].set_value("Churn Prediction").run()
    at.button[0].click().run()
    assert not at.exception
    assert any("not** saved" in w.value or "not saved" in w.value for w in at.warning)
    assert any(m.label == "Risk category" for m in at.metric)


def test_prediction_history_reports_backend_connection_error(monkeypatch):
    monkeypatch.setattr("src.config.API_URL", "http://127.0.0.1:9")
    at = AppTest.from_file("frontend/app.py", default_timeout=90).run()
    at.sidebar.radio[0].set_value("Prediction History").run()
    assert not at.exception
    assert any("Cannot connect to the FastAPI backend" in e.value for e in at.error)
