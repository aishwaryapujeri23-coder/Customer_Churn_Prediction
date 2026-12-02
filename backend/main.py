"""FastAPI application.  Run:  uvicorn backend.main:app --reload"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from backend.routes import router
from src.predict import ChurnPredictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the selected model once at start-up (same pipeline as training)."""
    if getattr(app.state, "predictor", None) is None:
        try:
            app.state.predictor = ChurnPredictor()
            logger.info("Loaded model: %s", app.state.predictor.model_name)
        except Exception:
            logger.exception("Model could not be loaded; /predict will return 503")
            app.state.predictor = None
    yield


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Historical churn classification for telecom customers (IBM Telco dataset).",
    version="1.0.0", lifespan=lifespan,
)
app.include_router(router)


@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error")
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
