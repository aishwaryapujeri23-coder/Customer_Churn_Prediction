"""Train, tune and persist exactly four classifiers on one shared stratified split.

Run:  python -m src.train
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.data_loader import load_clean, make_split
from src.estimators import EarlyStoppingXGBClassifier
from src.feature_engineering import build_pipeline, build_xgboost_pipeline
from src.preprocessing import prepare_xy

logger = logging.getLogger(__name__)

CV_SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def get_estimator_and_space(name: str, y_train: pd.Series) -> tuple[BaseEstimator, dict]:
    """Return (base classifier, hyper-parameter search space) for one model."""
    rs = config.RANDOM_STATE
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    if name == "logistic_regression":
        est = LogisticRegression(solver="liblinear", max_iter=2000, random_state=rs)
        space = {
            "C": loguniform(1e-3, 1e2),
            "penalty": ["l1", "l2"],
            "class_weight": [None, "balanced"],
        }
    elif name == "decision_tree":
        est = DecisionTreeClassifier(random_state=rs)
        space = {
            "max_depth": [3, 4, 5, 6, 8, 10, None],
            "min_samples_leaf": [2, 5, 10, 20, 50],
            "min_samples_split": [5, 10, 20, 50],
            "criterion": ["gini", "entropy"],
            "ccp_alpha": [0.0, 0.0005, 0.001, 0.002],
            "class_weight": [None, "balanced"],
        }
    elif name == "random_forest":
        est = RandomForestClassifier(random_state=rs, n_jobs=-1)
        space = {
            "n_estimators": [200, 300, 500],
            "max_depth": [6, 8, 12, 16, None],
            "min_samples_leaf": [2, 5, 10, 20],
            "max_features": ["sqrt", 0.3, 0.5],
            "class_weight": [None, "balanced", "balanced_subsample"],
        }
    elif name == "xgboost":
        est = EarlyStoppingXGBClassifier(random_state=rs, n_jobs=-1)
        space = {
            "n_estimators": randint(300, 901),
            "max_depth": randint(2, 7),
            "learning_rate": loguniform(0.01, 0.2),
            "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.5, 0.5),
            "min_child_weight": [1, 3, 5, 10],
            "reg_alpha": loguniform(1e-4, 5.0),
            "reg_lambda": loguniform(0.1, 30),
            "gamma": [0.0, 0.05, 0.1, 0.25],
            "scale_pos_weight": [1.0, pos_weight],
        }
    else:
        raise ValueError(f"Unknown model name: {name}")
    return est, space


def _select_f1_threshold(y_true: pd.Series, probabilities: np.ndarray) -> tuple[float, float]:
    """Choose the F1-maximizing threshold from training-only repeated OOF predictions."""
    from sklearn.metrics import f1_score, precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if not len(thresholds):
        raise ValueError("Cannot select a decision threshold without probability thresholds.")
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    best_idx = int(np.argmax(f1))
    threshold = float(thresholds[best_idx])
    return threshold, float(f1_score(y_true, probabilities >= threshold, zero_division=0))


def _summarize_scores(scores: dict, prefix: str) -> dict:
    return {
        metric: {
            "mean": float(np.mean(scores[f"{prefix}_{metric}"])),
            "std": float(np.std(scores[f"{prefix}_{metric}"])),
        }
        for metric in CV_SCORING
    }


def train_model(
    name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int | None = None,
    cv_folds: int = config.CV_FOLDS,
    cv_repeats: int = config.CV_REPEATS,
) -> tuple[object, dict]:
    """Tune one model using repeated stratified CV and PR-AUC on training data only."""
    est, space = get_estimator_and_space(name, y_train)
    pipe = build_xgboost_pipeline(est) if name == "xgboost" else build_pipeline(est)
    param_dist = {f"model__{key}": values for key, values in space.items()}
    splitter = RepeatedStratifiedKFold(
        n_splits=cv_folds, n_repeats=cv_repeats, random_state=config.RANDOM_STATE
    )
    folds = list(splitter.split(X_train, y_train))
    n_iter = config.SEARCH_ITERATIONS[name] if n_iter is None else n_iter
    if n_iter < 1:
        raise ValueError("n_iter must be at least 1")
    search = RandomizedSearchCV(
        pipe,
        param_dist,
        n_iter=n_iter,
        scoring=config.SEARCH_SCORING,
        cv=folds,
        refit=True,
        random_state=config.RANDOM_STATE,
        n_jobs=1 if name in ("random_forest", "xgboost") else -1,
        error_score="raise",
        return_train_score=False,
    )
    logger.info(
        "Tuning %s (%d candidates x %d repeated folds)",
        name,
        n_iter,
        len(folds),
    )
    started = time.perf_counter()
    search.fit(X_train, y_train)
    search_seconds = time.perf_counter() - started

    best = search.best_estimator_
    cv_result = cross_validate(
        best,
        X_train,
        y_train,
        cv=folds,
        scoring=CV_SCORING,
        n_jobs=1,
        return_train_score=True,
        return_estimator=True,
        error_score="raise",
    )
    oof_sums = np.zeros(len(y_train), dtype=float)
    oof_counts = np.zeros(len(y_train), dtype=int)
    for estimator, (_, validation_indices) in zip(cv_result["estimator"], folds):
        probabilities = estimator.predict_proba(X_train.iloc[validation_indices])[:, 1]
        oof_sums[validation_indices] += probabilities
        oof_counts[validation_indices] += 1
    if not np.all(oof_counts == cv_repeats):
        raise RuntimeError("Repeated CV did not produce the expected OOF prediction count per row.")
    oof_probabilities = oof_sums / oof_counts
    threshold, oof_f1 = _select_f1_threshold(y_train, oof_probabilities)
    training_total = time.perf_counter() - started

    info = {
        "display_name": config.DISPLAY_NAMES[name],
        "best_params": {key.removeprefix("model__"): _jsonable(value)
                        for key, value in search.best_params_.items()},
        "search_best_cv_pr_auc": float(search.best_score_),
        "n_iter": int(n_iter),
        "cv_folds": int(cv_folds),
        "cv_repeats": int(cv_repeats),
        "cv": _summarize_scores(cv_result, "test"),
        "cv_train": _summarize_scores(cv_result, "train"),
        "threshold": threshold,
        "threshold_selection": {
            "method": "maximum F1",
            "source": "mean probability from repeated out-of-fold training predictions",
            "oof_f1": oof_f1,
            "oof_predictions_per_row": int(cv_repeats),
        },
        "early_stopping": ({
            "enabled": True,
            "eval_metric": "aucpr",
            "rounds": int(best.named_steps["model"].early_stopping_rounds),
            "best_iteration": int(best.named_steps["model"].best_iteration_),
            "validation_source": "inner stratified holdout from each training fold only",
        } if name == "xgboost" else {"enabled": False}),
        "search_time_seconds": float(search_seconds),
        "training_time_seconds": float(training_total),
        "final_fit_time_seconds": float(search.refit_time_),
        "_oof_probabilities": oof_probabilities.tolist(),
    }
    logger.info(
        "%s done: CV PR-AUC=%.4f, OOF threshold=%.4f, %.1fs",
        name,
        search.best_score_,
        threshold,
        training_total,
    )
    return best, info


def _jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def train_all(
    models_dir: Path = config.MODELS_DIR,
    n_iter: int | None = None,
    cv_folds: int = config.CV_FOLDS,
    df: pd.DataFrame | None = None,
    names: list[str] | None = None,
    save_split: bool = True,
    cv_repeats: int = config.CV_REPEATS,
    reports_dir: Path = config.REPORTS_DIR,
) -> dict:
    """Train the four models on the shared split and persist pipelines + training reports."""
    models_dir, reports_dir = Path(models_dir), Path(reports_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    df = load_clean() if df is None else df
    train_df, test_df = make_split(df, save=save_split)
    X_train, y_train = prepare_xy(train_df)
    requested_names = names or config.MODEL_NAMES
    summary: dict = {}
    oof_probabilities: dict[str, list[float]] = {}
    summary_path = models_dir / "training_summary.json"
    oof_path = reports_dir / "oof_training_predictions.csv"
    existing_oof = None
    can_merge = set(requested_names) != set(config.MODEL_NAMES) and summary_path.exists() and oof_path.exists()
    existing_payload = json.loads(summary_path.read_text()) if can_merge else None
    if can_merge:
        existing_oof = pd.read_csv(oof_path)
        if (len(existing_oof) != len(train_df)
                or not np.array_equal(existing_oof[config.ID_COL], train_df[config.ID_COL].to_numpy())
                or not np.array_equal(existing_oof["actual_churn"], y_train.to_numpy())):
            raise ValueError("Existing OOF predictions do not match the current training split.")
    for name in requested_names:
        pipeline, info = train_model(
            name, X_train, y_train, n_iter=n_iter, cv_folds=cv_folds, cv_repeats=cv_repeats
        )
        oof_probabilities[name] = info.pop("_oof_probabilities")
        joblib.dump(pipeline, models_dir / f"{name}.joblib")
        summary[name] = info

    if can_merge and existing_payload is not None:
        merged_models = {**existing_payload["models"], **summary}
        summary = {name: merged_models[name] for name in config.MODEL_NAMES if name in merged_models}
    if existing_oof is not None:
        for name in summary:
            column = f"{name}_probability"
            if name not in oof_probabilities and column in existing_oof:
                oof_probabilities[name] = existing_oof[column].tolist()

    payload = {
        "random_state": config.RANDOM_STATE,
        "test_size": config.TEST_SIZE,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "search_scoring": config.SEARCH_SCORING,
        "cv_protocol": {
            "splitter": "RepeatedStratifiedKFold",
            "n_splits": int(cv_folds),
            "n_repeats": int(cv_repeats),
            "random_state": config.RANDOM_STATE,
        },
        "threshold_selection": "F1 maximized on mean repeated out-of-fold training probabilities",
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "models": summary,
    }
    (models_dir / "training_summary.json").write_text(json.dumps(payload, indent=2))
    (config.THRESHOLDS_PATH if models_dir == config.MODELS_DIR
     else models_dir / config.THRESHOLDS_PATH.name).write_text(
        json.dumps({name: info["threshold"] for name, info in summary.items()}, indent=2)
    )
    oof_frame = pd.DataFrame({
        config.ID_COL: train_df[config.ID_COL].to_numpy(),
        "actual_churn": y_train.to_numpy(),
    })
    for name, probabilities in oof_probabilities.items():
        oof_frame[f"{name}_probability"] = probabilities
    oof_frame.to_csv(oof_path, index=False)
    write_training_log(payload, reports_dir / "train_log.txt")
    return payload


def write_training_log(payload: dict, path: Path) -> None:
    """Write a concise, reproducible record of the completed training run."""
    protocol = payload["cv_protocol"]
    lines = [
        f"Training completed: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"Python: {payload['environment']['python']}",
        f"scikit-learn: {payload['environment']['scikit_learn']}",
        f"XGBoost: {payload['environment']['xgboost']}",
        f"Train/test rows: {payload['n_train']}/{payload['n_test']}",
        f"Split: stratified {payload['test_size']:.0%} test, random_state={payload['random_state']}",
        f"Search scoring: {payload['search_scoring']}",
        f"CV: {protocol['splitter']}(n_splits={protocol['n_splits']}, "
        f"n_repeats={protocol['n_repeats']}, random_state={protocol['random_state']})",
        "Model results (best CV PR-AUC, OOF threshold, iterations, elapsed seconds):",
    ]
    for name, model in payload["models"].items():
        lines.append(
            f"- {name}: {model['search_best_cv_pr_auc']:.6f}, "
            f"threshold={model['threshold']:.6f}, n_iter={model['n_iter']}, "
            f"elapsed={model['training_time_seconds']:.1f}s"
        )
    Path(path).write_text("\n".join(lines) + "\n")


def load_model(name: str, models_dir: Path = config.MODELS_DIR):
    """Load a persisted pipeline by model name."""
    path = Path(models_dir) / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Trained model not found: {path}. Run `python -m src.train` first.")
    return joblib.load(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the four churn classifiers.")
    parser.add_argument("--n-iter", type=int, default=None, help="override search iterations (quick runs)")
    parser.add_argument("--models", nargs="+", choices=config.MODEL_NAMES, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    train_all(n_iter=args.n_iter, names=args.models)


if __name__ == "__main__":
    main()
