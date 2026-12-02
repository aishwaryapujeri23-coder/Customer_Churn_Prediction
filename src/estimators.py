"""Reusable model estimators with training-fold-only validation behavior."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier

from src import config
from src.feature_engineering import build_preprocessor


class EarlyStoppingXGBClassifier(ClassifierMixin, BaseEstimator):
    """XGBoost classifier with a training-only early-stop holdout per estimator fit.

    The validation subset is drawn only from the current CV training fold. Preprocessing is fit
    on the inner fit subset, early stopping selects the number of trees, then the estimator and
    preprocessor are refit on the complete CV training fold.
    """

    def __init__(
        self,
        n_estimators: int = 600,
        max_depth: int = 3,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        min_child_weight: int = 3,
        reg_alpha: float = 0.0,
        reg_lambda: float = 1.0,
        gamma: float = 0.0,
        scale_pos_weight: float = 1.0,
        early_stopping_rounds: int = 40,
        validation_size: float = 0.15,
        random_state: int = config.RANDOM_STATE,
        n_jobs: int = -1,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.scale_pos_weight = scale_pos_weight
        self.early_stopping_rounds = early_stopping_rounds
        self.validation_size = validation_size
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _new_estimator(self, n_estimators: int, early_stopping: bool = False) -> XGBClassifier:
        params = {
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "tree_method": "hist",
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            "verbosity": 0,
            "n_estimators": n_estimators,
            "max_depth": self.max_depth,
            "learning_rate": self.learning_rate,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "min_child_weight": self.min_child_weight,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "gamma": self.gamma,
            "scale_pos_weight": self.scale_pos_weight,
        }
        if early_stopping:
            params["early_stopping_rounds"] = self.early_stopping_rounds
        return XGBClassifier(**params)

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray):
        y_values = np.asarray(y, dtype=int)
        fit_idx, valid_idx = train_test_split(
            np.arange(len(y_values)),
            test_size=self.validation_size,
            random_state=self.random_state,
            stratify=y_values,
        )

        early_preprocessor = build_preprocessor()
        fit_features = early_preprocessor.fit_transform(X.iloc[fit_idx], y_values[fit_idx])
        valid_features = early_preprocessor.transform(X.iloc[valid_idx])
        early_model = self._new_estimator(self.n_estimators, early_stopping=True)
        early_model.fit(
            fit_features,
            y_values[fit_idx],
            eval_set=[(valid_features, y_values[valid_idx])],
            verbose=False,
        )
        self.best_iteration_ = int(getattr(early_model, "best_iteration", self.n_estimators - 1))

        self.preprocessor_ = build_preprocessor()
        all_features = self.preprocessor_.fit_transform(X, y_values)
        self.estimator_ = self._new_estimator(max(1, self.best_iteration_ + 1))
        self.estimator_.fit(all_features, y_values, verbose=False)
        self.classes_ = self.estimator_.classes_
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform_features(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "preprocessor_")
        return self.preprocessor_.transform(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(self.transform_features(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
