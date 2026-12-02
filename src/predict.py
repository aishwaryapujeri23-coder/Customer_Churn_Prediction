"""Independent prediction module: raw customer fields -> churn probability, risk, factors, actions.

Usage:  python -m src.predict            (runs a demo on one customer from the test split)
"""
from __future__ import annotations

import logging
import json
from pathlib import Path

import pandas as pd

from src import config
from src.explainability import ChurnExplainer, selected_model_name
from src.preprocessing import clean_inference_frame
from src.retention import retention_suggestions
from src.train import load_model

logger = logging.getLogger(__name__)


def risk_category(probability: float, low: float = config.RISK_LOW_THRESHOLD,
                  high: float = config.RISK_HIGH_THRESHOLD) -> str:
    """Low (< low), Medium (low <= p < high), High (>= high). Operational thresholds."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"probability must be within [0, 1], got {probability}")
    if low >= high:
        raise ValueError("low threshold must be smaller than high threshold")
    return "Low" if probability < low else "Medium" if probability < high else "High"


class ChurnPredictor:
    """Loads one trained pipeline and scores customers with the exact training preprocessing."""

    def __init__(self, model_name: str | None = None, models_dir: Path = config.MODELS_DIR,
                 threshold: float | None = None,
                 low: float = config.RISK_LOW_THRESHOLD, high: float = config.RISK_HIGH_THRESHOLD):
        self.models_dir = Path(models_dir)
        self.model_name = model_name or selected_model_name(self.models_dir)
        self.pipeline = load_model(self.model_name, self.models_dir)
        self.threshold = self._load_threshold(threshold)
        self.low, self.high = low, high
        self._explainer: ChurnExplainer | None = None

    def _load_threshold(self, override: float | None) -> float:
        if override is not None:
            return override
        path = self.models_dir / config.THRESHOLDS_PATH.name
        if not path.exists():
            return config.CLASSIFICATION_THRESHOLD
        thresholds = json.loads(path.read_text())
        return float(thresholds.get(self.model_name, config.CLASSIFICATION_THRESHOLD))

    @property
    def explainer(self) -> ChurnExplainer:
        if self._explainer is None:  # built lazily: SHAP set-up costs a little time
            self._explainer = ChurnExplainer(self.pipeline, self.model_name)
        return self._explainer

    def predict_proba(self, df: pd.DataFrame) -> pd.Series:
        """Churn probability for each row of raw customer data."""
        X = clean_inference_frame(df)
        return pd.Series(self.pipeline.predict_proba(X)[:, 1], index=df.index, name="churn_probability")

    def predict_one(self, customer: dict, explain: bool = True, top_n: int = 5) -> dict:
        """Score one customer dictionary (dataset column names)."""
        df = pd.DataFrame([customer])
        p = float(self.predict_proba(df).iloc[0])
        result = {
            "customer_id": customer.get(config.ID_COL),
            "predicted_churn": "Yes" if p >= self.threshold else "No",
            "churn_probability": p,
            "retention_probability": 1.0 - p,
            "risk_category": risk_category(p, self.low, self.high),
            "model_name": self.model_name,
            "contributing_factors": None,
            "retention_suggestions": retention_suggestions(customer),
        }
        if explain:
            try:
                result["contributing_factors"] = self.explainer.top_factors(df, n=top_n)
                result["explanation_unit"] = self.explainer.unit
            except Exception:  # explanation must never break scoring
                logger.exception("SHAP explanation failed")
        return result


if __name__ == "__main__":
    from src.data_loader import load_split

    logging.basicConfig(level=logging.INFO)
    _, test_df = load_split()
    row = test_df.iloc[0].to_dict()
    out = ChurnPredictor().predict_one(row)
    print({k: v for k, v in out.items() if k != "contributing_factors"})
    print(out["contributing_factors"])
    print("Actual label:", row[config.TARGET])
