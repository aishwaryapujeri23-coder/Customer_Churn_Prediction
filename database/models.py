"""SQLAlchemy ORM models (mirror database/schema.sql)."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class Customer(Base):
    __tablename__ = "customers"
    customer_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    gender: Mapped[str] = mapped_column(String(10))
    senior_citizen: Mapped[bool] = mapped_column(Boolean)
    partner: Mapped[bool] = mapped_column(Boolean)
    dependents: Mapped[bool] = mapped_column(Boolean)
    tenure: Mapped[int] = mapped_column(Integer)
    contract: Mapped[str] = mapped_column(String(20))
    internet_service: Mapped[str] = mapped_column(String(20))
    monthly_charges: Mapped[float] = mapped_column(Numeric(8, 2, asdecimal=False))
    total_charges: Mapped[float] = mapped_column(Numeric(10, 2, asdecimal=False))
    churn: Mapped[bool] = mapped_column(Boolean)
    __table_args__ = (
        Index("idx_customers_contract", "contract"),
        Index("idx_customers_churn", "churn"),
        Index("idx_customers_internet", "internet_service"),
        CheckConstraint("tenure >= 0", name="chk_customers_tenure"),
    )

    def to_dict(self) -> dict:
        return {c.name: getattr(self, c.name) for c in self.__table__.columns}


class Prediction(Base):
    __tablename__ = "predictions"
    prediction_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    customer_id: Mapped[str | None] = mapped_column(
        String(20), ForeignKey("customers.customer_id", ondelete="SET NULL", onupdate="CASCADE"),
        nullable=True)
    churn_probability: Mapped[float] = mapped_column(Numeric(6, 5, asdecimal=False))
    predicted_churn: Mapped[bool] = mapped_column(Boolean)
    risk_category: Mapped[str] = mapped_column(String(10))
    model_name: Mapped[str] = mapped_column(String(50))
    prediction_timestamp: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, server_default=func.current_timestamp())
    __table_args__ = (
        Index("idx_predictions_customer", "customer_id"),
        Index("idx_predictions_timestamp", "prediction_timestamp"),
        Index("idx_predictions_risk", "risk_category"),
        CheckConstraint(
            "churn_probability BETWEEN 0 AND 1",
            name="chk_predictions_probability",
        ),
    )

    def to_dict(self) -> dict:
        d = {c.name: getattr(self, c.name) for c in self.__table__.columns}
        d["prediction_timestamp"] = self.prediction_timestamp.isoformat() if self.prediction_timestamp else None
        return d


class ModelMetric(Base):
    __tablename__ = "model_metrics"
    metric_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(50))
    accuracy: Mapped[float] = mapped_column(Float)
    precision: Mapped[float] = mapped_column(Float)
    recall: Mapped[float] = mapped_column(Float)
    f1_score: Mapped[float] = mapped_column(Float)
    roc_auc: Mapped[float] = mapped_column(Float)
    pr_auc: Mapped[float] = mapped_column(Float)
    training_time: Mapped[float] = mapped_column(Float)
    __table_args__ = (Index("idx_metrics_model", "model_name"),)

    def to_dict(self) -> dict:
        return {c.name: getattr(self, c.name) for c in self.__table__.columns}
