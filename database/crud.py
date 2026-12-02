"""CRUD operations for customers, predictions and model metrics."""
from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from sqlalchemy import delete, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from database.models import Customer, ModelMetric, Prediction
from src import config

logger = logging.getLogger(__name__)


class DatabaseError(RuntimeError):
    """Wraps lower-level SQLAlchemy errors with a readable message."""


def _guard(fn):
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except SQLAlchemyError as exc:
            if args and isinstance(args[0], Session):
                args[0].rollback()
            logger.exception("Database error in %s", fn.__name__)
            raise DatabaseError(f"{fn.__name__} failed: {exc.__class__.__name__}") from exc
    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


# ------------------------------------------------------------------ customers
def customer_from_row(row: pd.Series | dict) -> Customer:
    """Map a cleaned dataset row to a Customer ORM object."""
    return Customer(
        customer_id=row[config.ID_COL], gender=row["gender"], senior_citizen=bool(row["SeniorCitizen"]),
        partner=row["Partner"] == "Yes", dependents=row["Dependents"] == "Yes", tenure=int(row["tenure"]),
        contract=row["Contract"], internet_service=row["InternetService"],
        monthly_charges=float(row["MonthlyCharges"]), total_charges=float(row["TotalCharges"]),
        churn=row[config.TARGET] == "Yes",
    )


@_guard
def load_customers(session: Session, df: pd.DataFrame, batch_size: int = 1000) -> int:
    """Insert dataset rows that are not yet stored. Returns number inserted (idempotent)."""
    existing = set(session.scalars(select(Customer.customer_id)))
    new = [customer_from_row(r) for r in df.to_dict("records") if r[config.ID_COL] not in existing]
    for i in range(0, len(new), batch_size):
        session.add_all(new[i:i + batch_size])
        session.flush()
    session.commit()
    return len(new)


@_guard
def get_customer(session: Session, customer_id: str) -> Customer | None:
    return session.get(Customer, customer_id)


@_guard
def list_customers(session: Session, skip: int = 0, limit: int = 100, customer_id: str | None = None,
                   contract: str | None = None, churn: bool | None = None) -> list[Customer]:
    stmt = select(Customer).order_by(Customer.customer_id)
    if customer_id:
        stmt = stmt.where(Customer.customer_id.like(f"%{customer_id}%"))
    if contract:
        stmt = stmt.where(Customer.contract == contract)
    if churn is not None:
        stmt = stmt.where(Customer.churn == churn)
    return list(session.scalars(stmt.offset(skip).limit(limit)))


@_guard
def count_customers(session: Session) -> int:
    return int(session.scalar(select(func.count()).select_from(Customer)) or 0)


@_guard
def create_customer(session: Session, **fields: Any) -> Customer:
    obj = Customer(**fields)
    session.add(obj)
    session.commit()
    return obj


@_guard
def update_customer(session: Session, customer_id: str, **fields: Any) -> Customer | None:
    obj = session.get(Customer, customer_id)
    if obj is None:
        return None
    for k, v in fields.items():
        setattr(obj, k, v)
    session.commit()
    return obj


@_guard
def delete_customer(session: Session, customer_id: str) -> bool:
    obj = session.get(Customer, customer_id)
    if obj is None:
        return False
    session.delete(obj)
    session.commit()
    return True


# ------------------------------------------------------------------ predictions
@_guard
def save_prediction(session: Session, result: dict) -> Prediction:
    """Store a prediction. Unknown customer IDs are stored as NULL (FK to customers table)."""
    cid = result.get("customer_id")
    if cid is not None and session.get(Customer, cid) is None:
        logger.info("Customer %s not in customers table; storing prediction without link", cid)
        cid = None
    obj = Prediction(
        customer_id=cid, churn_probability=float(result["churn_probability"]),
        predicted_churn=result["predicted_churn"] in (True, "Yes"), risk_category=result["risk_category"],
        model_name=result["model_name"],
    )
    session.add(obj)
    session.commit()
    return obj


@_guard
def list_predictions(session: Session, skip: int = 0, limit: int = 100,
                     customer_id: str | None = None) -> list[Prediction]:
    stmt = select(Prediction).order_by(Prediction.prediction_timestamp.desc(), Prediction.prediction_id.desc())
    if customer_id:
        stmt = stmt.where(Prediction.customer_id == customer_id)
    return list(session.scalars(stmt.offset(skip).limit(limit)))


@_guard
def get_prediction(session: Session, prediction_id: int) -> Prediction | None:
    return session.get(Prediction, prediction_id)


@_guard
def delete_prediction(session: Session, prediction_id: int) -> bool:
    obj = session.get(Prediction, prediction_id)
    if obj is None:
        return False
    session.delete(obj)
    session.commit()
    return True


# ------------------------------------------------------------------ metrics
@_guard
def replace_model_metrics(session: Session, metrics: dict) -> int:
    """Replace stored metrics with the (test-set) metrics from reports/metrics.json."""
    session.execute(delete(ModelMetric))
    for name, m in metrics["models"].items():
        t = m["test"]
        session.add(ModelMetric(
            model_name=name, accuracy=t["accuracy"], precision=t["precision"], recall=t["recall"],
            f1_score=t["f1"], roc_auc=t["roc_auc"], pr_auc=t["pr_auc"],
            training_time=m["training_time_seconds"]))
    session.commit()
    return len(metrics["models"])


@_guard
def list_model_metrics(session: Session) -> list[ModelMetric]:
    return list(session.scalars(select(ModelMetric).order_by(ModelMetric.metric_id)))
