"""SHAP explanations for the selected (or any) trained pipeline.

SHAP values describe how the *model* arrives at a prediction. They show association learned
from historical data, not causal effects of changing a feature.

Run:  python -m src.explainability
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src import config
from src.data_loader import load_split
from src.feature_engineering import transform_features
from src.preprocessing import clean_inference_frame, prepare_xy
from src.train import load_model

logger = logging.getLogger(__name__)
TREE_MODELS = ("decision_tree", "random_forest", "xgboost")


def selected_model_name(models_dir: Path = config.MODELS_DIR) -> str:
    """Name of the model chosen by :mod:`src.evaluate`."""
    path = Path(models_dir) / "selected_model.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.evaluate` first.")
    return json.loads(path.read_text())["selected_model"]


class ChurnExplainer:
    """SHAP wrapper bound to one trained pipeline.

    Units: log-odds for Logistic Regression / XGBoost, probability for Decision Tree / Random Forest.
    """

    def __init__(self, pipeline, model_name: str, background: pd.DataFrame | None = None,
                 background_size: int = 200):
        self.pipeline = pipeline
        self.model_name = model_name
        self.unit = "log-odds" if model_name in ("logistic_regression", "xgboost") else "probability"
        if background is None:
            train_df, _ = load_split()
            background, _ = prepare_xy(train_df)
        background = background.sample(min(background_size, len(background)), random_state=config.RANDOM_STATE)
        self.background = transform_features(pipeline, background)
        model = pipeline.named_steps["model"]
        if model_name in TREE_MODELS:
            if model_name == "xgboost" and hasattr(model, "estimator_"):
                model = model.estimator_
            self.explainer = shap.TreeExplainer(model)
        else:
            self.explainer = shap.LinearExplainer(model, self.background)

    def _transform(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        return transform_features(self.pipeline, clean_inference_frame(X_raw))

    def shap_values(self, X_raw: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
        """Return (n_rows x n_features SHAP matrix for the churn class, transformed features)."""
        Xt = self._transform(X_raw)
        values = self.explainer.shap_values(Xt)
        if isinstance(values, list):               # older shap: one array per class
            values = values[1]
        values = np.asarray(values)
        if values.ndim == 3:                       # newer shap: (rows, features, classes)
            values = values[:, :, 1]
        return values, Xt

    def base_value(self) -> float:
        ev = np.atleast_1d(self.explainer.expected_value)
        return float(ev[-1])

    def global_importance(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        """Mean |SHAP| per encoded feature (descending)."""
        values, Xt = self.shap_values(X_raw)
        imp = pd.DataFrame({"feature": Xt.columns, "mean_abs_shap": np.abs(values).mean(axis=0)})
        return imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    def explain_customer(self, row_raw: pd.DataFrame, top_n: int | None = None) -> pd.DataFrame:
        """Per-feature contributions for a single customer row, sorted by |SHAP|."""
        values, Xt = self.shap_values(row_raw.iloc[[0]])
        out = pd.DataFrame({
            "feature": Xt.columns, "feature_value": Xt.iloc[0].to_numpy(),
            "shap_value": values[0],
        })
        out["direction"] = np.where(out["shap_value"] > 0, "increases churn risk", "decreases churn risk")
        out = out.reindex(out["shap_value"].abs().sort_values(ascending=False).index).reset_index(drop=True)
        return out.head(top_n) if top_n else out

    def top_factors(self, row_raw: pd.DataFrame, n: int = 5) -> dict[str, list[dict]]:
        """Top positive and negative contributors for one customer."""
        exp = self.explain_customer(row_raw)
        exp = exp[exp["shap_value"] != 0]
        pos = exp[exp["shap_value"] > 0].head(n)
        neg = exp[exp["shap_value"] < 0].head(n)
        fmt = lambda d: d[["feature", "feature_value", "shap_value"]].to_dict("records")  # noqa: E731
        return {"increase_risk": fmt(pos), "decrease_risk": fmt(neg)}

    def save_plots(self, X_raw: pd.DataFrame, fig_dir: Path = config.FIGURES_DIR) -> dict[str, Path]:
        """Write SHAP summary (beeswarm) and bar plots."""
        fig_dir = Path(fig_dir)
        fig_dir.mkdir(parents=True, exist_ok=True)
        values, Xt = self.shap_values(X_raw)
        paths = {}
        plt.figure(figsize=(9, 8))
        shap.summary_plot(values, Xt, max_display=20, show=False)
        plt.title(f"SHAP summary - {config.DISPLAY_NAMES[self.model_name]} ({self.unit})")
        plt.tight_layout(); paths["summary"] = fig_dir / "shap_summary.png"
        plt.savefig(paths["summary"], dpi=130, bbox_inches="tight"); plt.close()
        plt.figure(figsize=(9, 7))
        shap.summary_plot(values, Xt, plot_type="bar", max_display=20, show=False)
        plt.title(f"Mean |SHAP| - {config.DISPLAY_NAMES[self.model_name]}")
        plt.tight_layout(); paths["bar"] = fig_dir / "shap_bar.png"
        plt.savefig(paths["bar"], dpi=130, bbox_inches="tight"); plt.close()
        return paths


def load_explainer(model_name: str | None = None, models_dir: Path = config.MODELS_DIR) -> ChurnExplainer:
    """Build an explainer for ``model_name`` (default: the selected model)."""
    name = model_name or selected_model_name(models_dir)
    return ChurnExplainer(load_model(name, models_dir), name)


def generate_reports(sample_size: int = 1000) -> pd.DataFrame:
    """Compute global importance on a test-set sample and save plots + CSV."""
    explainer = load_explainer()
    _, test_df = load_split()
    X_test, _ = prepare_xy(test_df)
    sample = X_test.sample(min(sample_size, len(X_test)), random_state=config.RANDOM_STATE)
    imp = explainer.global_importance(sample)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    imp.to_csv(config.REPORTS_DIR / "shap_global_importance.csv", index=False)
    explainer.save_plots(sample)
    (config.REPORTS_DIR / "shap_info.json").write_text(json.dumps(
        {"model": explainer.model_name, "unit": explainer.unit, "n_samples": int(len(sample)),
         "background_size": int(len(explainer.background))}, indent=2))
    return imp


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(generate_reports().head(15).to_string(index=False))
