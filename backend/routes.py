"""API routes."""
from __future__ import annotations

import logging
from typing import Iterator, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.orm import Session

from backend.schemas import CustomerFeatures, HealthResponse, PredictionResponse
from database import crud
from database.connection import check_connection, get_session_factory
from src import config

logger = logging.getLogger(__name__)
router = APIRouter()


def get_db(request: Request) -> Iterator[Session]:
    """Yield a DB session; 503 if the database cannot be reached."""
    factory = getattr(request.app.state, "session_factory", None)
    try:
        factory = factory or get_session_factory()
    except Exception as exc:  # config problem (e.g. DB_USER not set)
        raise HTTPException(status_code=503, detail=f"Database not configured: {exc}") from exc
    session = factory()
    try:
        yield session
    finally:
        session.close()


def _predictor(request: Request):
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run `python -m src.train` and `python -m src.evaluate`.")
    return predictor


@router.get("/", tags=["info"])
def root(request: Request) -> dict:
    predictor = getattr(request.app.state, "predictor", None)
    return {
        "application": "Customer Churn Prediction and Analysis System",
        "description": "Historical customer churn classification on the IBM Telco dataset (not validated future forecasting).",
        "model": predictor.model_name if predictor else None,
        "docs": "/docs",
        "risk_thresholds": {"low_below": config.RISK_LOW_THRESHOLD, "high_from": config.RISK_HIGH_THRESHOLD},
    }


@router.get("/health", response_model=HealthResponse, tags=["info"])
def health(request: Request) -> HealthResponse:
    predictor = getattr(request.app.state, "predictor", None)
    engine = getattr(request.app.state, "engine", None)
    try:
        ok, detail = check_connection(engine)
    except Exception as exc:  # e.g. DB settings missing
        ok, detail = False, str(exc)
    return HealthResponse(
        status="ok" if (ok and predictor) else "degraded", backend="up", model_loaded=predictor is not None,
        model_name=predictor.model_name if predictor else None,
        database="up" if ok else "down", database_detail=detail)


@router.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(payload: CustomerFeatures, request: Request) -> PredictionResponse:
    predictor = _predictor(request)
    customer = payload.model_dump()
    try:
        result = predictor.predict_one(customer)
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from exc

    saved, prediction_id, warning = False, None, None
    try:
        factory = getattr(request.app.state, "session_factory", None) or get_session_factory()
        with factory() as session:
            obj = crud.save_prediction(session, result)
            saved, prediction_id = True, obj.prediction_id
    except Exception as exc:  # history is best-effort; the prediction itself is still valid
        logger.warning("Could not save prediction: %s", exc)
        warning = "Prediction computed but could not be saved to the database."
    return PredictionResponse(**result, saved=saved, prediction_id=prediction_id, warning=warning)


@router.get("/customers", tags=["data"])
def customers(skip: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=1000),
              customer_id: Optional[str] = None, contract: Optional[str] = None,
              churn: Optional[bool] = None, db: Session = Depends(get_db)) -> dict:
    try:
        rows = crud.list_customers(db, skip, limit, customer_id, contract, churn)
        total = crud.count_customers(db)
    except crud.DatabaseError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"total": total, "count": len(rows), "items": [r.to_dict() for r in rows]}


@router.get("/predictions", tags=["data"])
def predictions(skip: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=1000),
                customer_id: Optional[str] = None, db: Session = Depends(get_db)) -> dict:
    try:
        rows = crud.list_predictions(db, skip, limit, customer_id)
    except crud.DatabaseError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"count": len(rows), "items": [r.to_dict() for r in rows]}


@router.get("/metrics", tags=["data"])
def metrics(request: Request) -> dict:
    """Model metrics from the database; falls back to reports/metrics.json if the DB is unavailable/empty."""
    try:
        factory = getattr(request.app.state, "session_factory", None) or get_session_factory()
        with factory() as session:
            rows = crud.list_model_metrics(session)
        if rows:
            return {"source": "database", "items": [r.to_dict() for r in rows]}
    except Exception as exc:
        logger.warning("Metrics from database unavailable: %s", exc)
    from src.evaluate import load_metrics
    try:
        data = load_metrics()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    items = [{"model_name": n, **{k: m["test"][k] for k in ("accuracy", "precision", "recall", "pr_auc", "roc_auc")},
              "f1_score": m["test"]["f1"], "training_time": m["training_time_seconds"]}
             for n, m in data["models"].items()]
    return {"source": "reports/metrics.json", "selected_model": data["selected_model"], "items": items}
