"""Evaluate the four trained pipelines on the untouched test set and select the final model.

Run:  python -m src.evaluate [--to-db]
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, learning_curve

from src import config
from src.data_loader import load_split
from src.preprocessing import prepare_xy
from src.train import CV_SCORING, load_model

logger = logging.getLogger(__name__)


def compute_metrics(y_true, proba, threshold: float = config.CLASSIFICATION_THRESHOLD) -> dict:
    """Threshold-dependent and threshold-free metrics for one model."""
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "classification_report": classification_report(
            y_true, pred, target_names=["Retained", "Churned"], output_dict=True, zero_division=0
        ),
    }


def select_model(models: dict, tolerance: float = config.SELECTION_TOLERANCE) -> tuple[str, str]:
    """Choose a model using training-only CV PR-AUC and recall; never inspect test scores."""
    cv_pr = {name: model["cv"]["pr_auc"]["mean"] for name, model in models.items()}
    best = max(cv_pr.values())
    candidates = [name for name, value in cv_pr.items() if best - value <= tolerance]
    chosen = max(candidates, key=lambda name: (models[name]["cv"]["recall"]["mean"], cv_pr[name]))
    reason = (
        f"Candidates within {tolerance:.3f} of the best CV PR-AUC ({best:.4f}): "
        f"{', '.join(config.DISPLAY_NAMES[candidate] for candidate in candidates)}. "
        f"Among them {config.DISPLAY_NAMES[chosen]} has the highest CV recall "
        f"({models[chosen]['cv']['recall']['mean']:.4f}). Selection used repeated training-set "
        "cross-validation only; the test set was not used to choose a model."
    )
    return chosen, reason


def _learning_curves(pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    sizes, train_scores, cv_scores = learning_curve(
        pipeline,
        X_train,
        y_train,
        train_sizes=config.LEARNING_CURVE_SIZES,
        cv=cv,
        scoring=config.SEARCH_SCORING,
        n_jobs=1,
        shuffle=True,
        random_state=config.RANDOM_STATE,
        error_score="raise",
    )
    return {
        "train_sizes": [int(size) for size in sizes],
        "train_pr_auc_mean": train_scores.mean(axis=1).astype(float).tolist(),
        "train_pr_auc_std": train_scores.std(axis=1).astype(float).tolist(),
        "cv_pr_auc_mean": cv_scores.mean(axis=1).astype(float).tolist(),
        "cv_pr_auc_std": cv_scores.std(axis=1).astype(float).tolist(),
        "cv_protocol": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "scoring": config.SEARCH_SCORING,
    }


def _fit_diagnostics(cv_train_pr_auc: float, cv_pr_auc: float, prevalence: float) -> dict:
    gap = cv_train_pr_auc - cv_pr_auc
    overfit = gap > 0.10
    underfit_limit = prevalence + 0.10
    underfit = cv_train_pr_auc < underfit_limit and cv_pr_auc < underfit_limit
    flags = []
    if overfit:
        flags.append("overfitting")
    if underfit:
        flags.append("underfitting")
    return {
        "cv_train_pr_auc": cv_train_pr_auc,
        "cv_pr_auc": cv_pr_auc,
        "train_cv_pr_auc_gap": gap,
        "overfit_flag": overfit,
        "underfit_flag": underfit,
        "underfit_pr_auc_limit": underfit_limit,
        "flags": flags or ["none"],
    }


def evaluate_all(
    models_dir: Path = config.MODELS_DIR,
    reports_dir: Path = config.REPORTS_DIR,
    threshold: float | None = None,
) -> dict:
    """Compare train/CV/test performance, create curves, and select using CV only."""
    models_dir, reports_dir = Path(models_dir), Path(reports_dir)
    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((models_dir / "training_summary.json").read_text())
    train_df, test_df = load_split()
    X_train, y_train = prepare_xy(train_df)
    X_test, y_test = prepare_xy(test_df)
    oof_path = reports_dir / "oof_training_predictions.csv"
    oof_frame = pd.read_csv(oof_path)
    if len(oof_frame) != len(y_train) or not np.array_equal(oof_frame["actual_churn"], y_train.to_numpy()):
        raise ValueError("Saved OOF labels do not match the current training split.")
    if not np.array_equal(oof_frame[config.ID_COL], train_df[config.ID_COL].to_numpy()):
        raise ValueError("Saved OOF customer IDs do not match the current training split.")

    baseline_path = reports_dir / "metrics_before_retraining.json"
    previous_metrics_path = reports_dir / "metrics.json"
    if not baseline_path.exists() and previous_metrics_path.exists():
        previous = json.loads(previous_metrics_path.read_text())
        if "thresholds" not in previous:
            baseline_path.write_text(json.dumps(previous, indent=2))

    models, test_curves, learning_curves = {}, {}, {}
    thresholds = {}
    for name in summary["models"]:
        pipe = load_model(name, models_dir)
        fitted = summary["models"][name]
        selected_threshold = float(threshold if threshold is not None else fitted["threshold"])
        thresholds[name] = selected_threshold

        train_result = compute_metrics(y_train, pipe.predict_proba(X_train)[:, 1], selected_threshold)
        test_probability = pipe.predict_proba(X_test)[:, 1]
        test_result = compute_metrics(y_test, test_probability, selected_threshold)
        oof_result = compute_metrics(
            y_train, oof_frame[f"{name}_probability"].to_numpy(), selected_threshold
        )
        cv_result = fitted["cv"]
        cv_train = fitted["cv_train"]
        diagnostics = _fit_diagnostics(
            cv_train["pr_auc"]["mean"], cv_result["pr_auc"]["mean"], float(y_train.mean())
        )
        models[name] = {
            "display_name": fitted["display_name"],
            "threshold": selected_threshold,
            "train": {key: value for key, value in train_result.items()
                      if key not in ("confusion_matrix", "classification_report")},
            "train_confusion_matrix": train_result["confusion_matrix"],
            "train_classification_report": train_result["classification_report"],
            "oof_training": {
                **{key: value for key, value in oof_result.items()
                   if key not in ("confusion_matrix", "classification_report")},
                "confusion_matrix": oof_result["confusion_matrix"],
                "classification_report": oof_result["classification_report"],
            },
            "cv": cv_result,
            "cv_train": cv_train,
            "test": {key: value for key, value in test_result.items()
                     if key not in ("confusion_matrix", "classification_report")},
            "confusion_matrix": test_result["confusion_matrix"],
            "classification_report": test_result["classification_report"],
            "fit_diagnostics": diagnostics,
            "threshold_selection": fitted["threshold_selection"],
            "best_params": fitted["best_params"],
            "early_stopping": fitted["early_stopping"],
            "training_time_seconds": fitted["training_time_seconds"],
            "final_fit_time_seconds": fitted["final_fit_time_seconds"],
        }
        fpr, tpr, _ = roc_curve(y_test, test_probability)
        precision, recall, _ = precision_recall_curve(y_test, test_probability)
        test_curves[name] = {
            "fpr": fpr.round(5).tolist(),
            "tpr": tpr.round(5).tolist(),
            "precision": precision.round(5).tolist(),
            "recall": recall.round(5).tolist(),
        }
        learning_curves[name] = _learning_curves(pipe, X_train, y_train)
        logger.info(
            "%s: CV PR-AUC=%.4f, test PR-AUC=%.4f, threshold=%.4f, flags=%s",
            name,
            cv_result["pr_auc"]["mean"],
            test_result["pr_auc"],
            selected_threshold,
            diagnostics["flags"],
        )

    selected, reason = select_model(models)
    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": {
            "random_state": config.RANDOM_STATE,
            "test_size": config.TEST_SIZE,
            "stratified": True,
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
        },
        "cv_protocol": summary["cv_protocol"],
        "threshold": config.CLASSIFICATION_THRESHOLD,
        "thresholds": thresholds,
        "cv_classification_threshold": 0.5,
        "threshold_selection": summary["threshold_selection"],
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "train_churn_rate": float(y_train.mean()),
        "test_churn_rate": float(y_test.mean()),
        "models": models,
        "selected_model": selected,
        "selection_reason": reason,
        "test_labels_used_for": "final reporting only; not tuning, threshold selection, or model selection",
    }
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (reports_dir / "curves.json").write_text(json.dumps(test_curves))
    (reports_dir / "learning_curves.json").write_text(json.dumps(learning_curves, indent=2))
    _write_learning_curve_csv(learning_curves, reports_dir / "learning_curves.csv")
    (models_dir / "selected_model.json").write_text(json.dumps(
        {"selected_model": selected, "display_name": config.DISPLAY_NAMES[selected], "reason": reason}, indent=2
    ))
    comparison_table(metrics).to_csv(reports_dir / "model_comparison.csv", index=False)
    _write_retraining_comparison(metrics, baseline_path, reports_dir)
    plot_all(metrics, test_curves, learning_curves, fig_dir)
    logger.info("Selected model: %s", selected)
    return metrics


def comparison_table(metrics: dict) -> pd.DataFrame:
    """One row per model with in-sample, repeated-CV and final test metrics."""
    rows = []
    metric_names = list(CV_SCORING)
    for model in metrics["models"].values():
        row = {
            "model": model["display_name"],
            "threshold": model["threshold"],
            "cv_pr_auc_mean": model["cv"]["pr_auc"]["mean"],
            "cv_pr_auc_std": model["cv"]["pr_auc"]["std"],
            "cv_recall_mean": model["cv"]["recall"]["mean"],
            "training_time_seconds": model["training_time_seconds"],
            "fit_flags": ", ".join(model["fit_diagnostics"]["flags"]),
            "train_cv_pr_auc_gap": model["fit_diagnostics"]["train_cv_pr_auc_gap"],
        }
        for metric in metric_names:
            row[f"train_{metric}"] = model["train"][metric]
            row[f"oof_{metric}"] = model["oof_training"][metric]
            row[f"cv_{metric}"] = model["cv"][metric]["mean"]
            row[f"cv_{metric}_std"] = model["cv"][metric]["std"]
            row[metric] = model["test"][metric]
        rows.append(row)
    return pd.DataFrame(rows).round(4)


def _write_learning_curve_csv(learning_curves: dict, path: Path) -> None:
    rows = []
    for name, curves in learning_curves.items():
        for index, size in enumerate(curves["train_sizes"]):
            rows.append({
                "model": config.DISPLAY_NAMES[name],
                "train_size": size,
                "train_pr_auc_mean": curves["train_pr_auc_mean"][index],
                "train_pr_auc_std": curves["train_pr_auc_std"][index],
                "cv_pr_auc_mean": curves["cv_pr_auc_mean"][index],
                "cv_pr_auc_std": curves["cv_pr_auc_std"][index],
            })
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_retraining_comparison(metrics: dict, baseline_path: Path, reports_dir: Path) -> None:
    """Compare against the previous saved test report without mixing threshold conventions."""
    if not baseline_path.exists():
        return
    baseline = json.loads(baseline_path.read_text())
    rows = []
    for name, current in metrics["models"].items():
        if name not in baseline.get("models", {}):
            continue
        old = baseline["models"][name]["test"]
        new = current["test"]
        row = {"model": current["display_name"]}
        for metric in ("pr_auc", "roc_auc", "precision", "recall", "f1", "accuracy"):
            row[f"old_{metric}"] = old[metric]
            row[f"new_{metric}"] = new[metric]
            row[f"delta_{metric}"] = new[metric] - old[metric]
        row["old_threshold"] = baseline.get("threshold", "not recorded")
        row["new_threshold"] = current["threshold"]
        rows.append(row)
    if not rows:
        return
    comparison = pd.DataFrame(rows).round(6)
    comparison.to_csv(reports_dir / "retraining_comparison.csv", index=False)
    best_old = max(rows, key=lambda row: row["old_pr_auc"])
    best_new = max(rows, key=lambda row: row["new_pr_auc"])
    lines = [
        "# Retraining comparison",
        "",
        "All new thresholds were selected by maximizing F1 on repeated out-of-fold training "
        "probabilities. The old report used one 0.5 threshold. PR-AUC and ROC-AUC are "
        "threshold-independent; precision, recall, F1, and accuracy are not directly "
        "like-for-like when thresholds differ.",
        "",
        f"- Previous best test PR-AUC: {best_old['model']} ({best_old['old_pr_auc']:.4f}).",
        f"- New best test PR-AUC: {best_new['model']} ({best_new['new_pr_auc']:.4f}).",
        "- Test labels were used only for this final comparison and reporting.",
        "",
        "| Model | Old test PR-AUC | New test PR-AUC | Change | Old ROC-AUC | New ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['old_pr_auc']:.4f} | {row['new_pr_auc']:.4f} | "
            f"{row['delta_pr_auc']:+.4f} | {row['old_roc_auc']:.4f} | {row['new_roc_auc']:.4f} |"
        )
    (reports_dir / "retraining_comparison.md").write_text("\n".join(lines) + "\n")


def plot_all(metrics: dict, curves: dict, learning_curves: dict, fig_dir: Path) -> None:
    """Save test-set comparison figures and training-only learning curves."""
    names = list(metrics["models"])
    label = {name: metrics["models"][name]["display_name"] for name in names}

    fig, ax = plt.subplots(figsize=(6, 5))
    for name in names:
        auc = metrics["models"][name]["test"]["roc_auc"]
        ax.plot(curves[name]["fpr"], curves[name]["tpr"], label=f"{label[name]} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "roc_comparison.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for name in names:
        ap = metrics["models"][name]["test"]["pr_auc"]
        ax.plot(curves[name]["recall"], curves[name]["precision"], label=f"{label[name]} (PR-AUC={ap:.3f})")
    ax.axhline(metrics["test_churn_rate"], color="k", ls="--", lw=1, label="Baseline (churn rate)")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curves (test set)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / "pr_comparison.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.6))
    for ax, name in zip(np.atleast_1d(axes), names):
        matrix = np.array(metrics["models"][name]["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, value, ha="center", va="center",
                    color="white" if value > matrix.max() / 2 else "black")
        ax.set(title=label[name], xticks=[0, 1], yticks=[0, 1],
               xticklabels=["Retained", "Churned"], yticklabels=["Retained", "Churned"],
               xlabel="Predicted", ylabel="Actual")
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrices.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in zip(axes, ["pr_auc", "recall"], ["CV PR-AUC", "CV recall"]):
        means = [metrics["models"][name]["cv"][key]["mean"] for name in names]
        stds = [metrics["models"][name]["cv"][key]["std"] for name in names]
        ax.bar([label[name] for name in names], means, yerr=stds, capsize=4, color="#4C78A8")
        ax.set(title=f"{title} (mean ± SD, training folds)", ylim=(0, 1))
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(fig_dir / "cv_comparison.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([label[name] for name in names],
           [metrics["models"][name]["training_time_seconds"] for name in names], color="#F58518")
    ax.set(ylabel="Seconds", title="Training time (tuning + final fit, CPU)")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(fig_dir / "training_time.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    for name in names:
        curve = learning_curves[name]
        ax.plot(curve["train_sizes"], curve["cv_pr_auc_mean"], marker="o", label=label[name])
    ax.set(xlabel="Training rows per fold", ylabel="Validation PR-AUC",
           title="Learning curves (training split only)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "learning_curve_comparison.png", dpi=130)
    plt.close(fig)

    for name in names:
        curve = learning_curves[name]
        fig, ax = plt.subplots(figsize=(6, 4))
        sizes = np.asarray(curve["train_sizes"])
        train_mean = np.asarray(curve["train_pr_auc_mean"])
        train_std = np.asarray(curve["train_pr_auc_std"])
        cv_mean = np.asarray(curve["cv_pr_auc_mean"])
        cv_std = np.asarray(curve["cv_pr_auc_std"])
        ax.plot(sizes, train_mean, marker="o", label="Training")
        ax.fill_between(sizes, train_mean - train_std, train_mean + train_std, alpha=0.15)
        ax.plot(sizes, cv_mean, marker="o", label="Cross-validation")
        ax.fill_between(sizes, cv_mean - cv_std, cv_mean + cv_std, alpha=0.15)
        ax.set(xlabel="Training rows per fold", ylabel="PR-AUC",
               title=f"Learning curve - {label[name]}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / f"learning_curve_{name}.png", dpi=130)
        plt.close(fig)


def load_metrics(path: Path = config.METRICS_PATH) -> dict:
    """Read the metrics file written by :func:`evaluate_all`."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.evaluate` first.")
    return json.loads(Path(path).read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained churn models.")
    parser.add_argument("--to-db", action="store_true", help="also store metrics in MySQL")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    metrics = evaluate_all()
    print(comparison_table(metrics).to_string(index=False))
    print("\nSelected model:", metrics["selected_model"], "\n", metrics["selection_reason"])
    if args.to_db:
        from database.connection import get_session_factory
        from database.crud import replace_model_metrics
        with get_session_factory()() as session:
            replace_model_metrics(session, metrics)
        print("Metrics stored in database.")


if __name__ == "__main__":
    main()
