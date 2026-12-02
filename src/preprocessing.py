"""Reusable data validation and cleaning (training and inference share this code)."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

logger = logging.getLogger(__name__)


def validate_schema(df: pd.DataFrame, require_target: bool = True) -> None:
    """Raise ValueError if required columns are missing."""
    required = config.RAW_COLUMNS if require_target else [
        c for c in config.RAW_COLUMNS if c not in (config.ID_COL, config.TARGET)
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw Telco frame without dropping any row.

    * strips whitespace in text columns
    * converts ``TotalCharges`` to numeric (blank strings become NaN)
    * blank ``TotalCharges`` with ``tenure == 0`` -> 0.0 (customer has not been billed yet)
    * any other missing ``TotalCharges`` -> ``tenure * MonthlyCharges`` (logged; none in this dataset)
    """
    validate_schema(df)
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or str(out[col].dtype).startswith("str"):
            out[col] = out[col].astype("string").str.strip().astype(object)
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    out = _fill_total_charges(out)
    out["SeniorCitizen"] = out["SeniorCitizen"].astype(int)
    out["tenure"] = out["tenure"].astype(int)
    return out


def clean_inference_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare unseen customer rows (no target) for the model pipeline.

    Returns only ``config.FEATURE_COLUMNS`` in training order.
    """
    validate_schema(df, require_target=False)
    out = df[config.FEATURE_COLUMNS].copy()
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    out = _fill_total_charges(out)
    out["SeniorCitizen"] = out["SeniorCitizen"].astype(int)
    return out


def _fill_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    missing = df["TotalCharges"].isna()
    if not missing.any():
        return df
    zero_tenure = missing & (df["tenure"] == 0)
    df.loc[zero_tenure, "TotalCharges"] = 0.0
    other = missing & ~zero_tenure
    if other.any():
        logger.warning("Estimating TotalCharges as tenure*MonthlyCharges for %d rows", other.sum())
        df.loc[other, "TotalCharges"] = df.loc[other, "tenure"] * df.loc[other, "MonthlyCharges"]
    return df


def consistency_report(df: pd.DataFrame) -> dict[str, int]:
    """Count violations of logical dataset rules (cleaned frame expected)."""
    addon_bad = ((df["InternetService"] == "No") & (df[config.ADDON_COLUMNS] != "No internet service").any(axis=1)).sum()
    addon_bad2 = ((df["InternetService"] != "No") & (df[config.ADDON_COLUMNS] == "No internet service").any(axis=1)).sum()
    expected = df["tenure"] * df["MonthlyCharges"]
    return {
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_customer_ids": int(df[config.ID_COL].duplicated().sum()),
        "negative_numeric_values": int((df[config.RAW_NUMERIC] < 0).any(axis=1).sum()),
        "no_phone_but_multiple_lines_value": int(((df["PhoneService"] == "No") & (df["MultipleLines"] != "No phone service")).sum()),
        "phone_but_no_phone_service_value": int(((df["PhoneService"] == "Yes") & (df["MultipleLines"] == "No phone service")).sum()),
        "no_internet_but_addon_value": int(addon_bad),
        "internet_but_no_internet_addon_value": int(addon_bad2),
        "zero_tenure_nonzero_total": int(((df["tenure"] == 0) & (df["TotalCharges"] != 0)).sum()),
        "total_differs_from_tenure_x_monthly_by_over_50pct": int(
            ((df["tenure"] > 0) & ((df["TotalCharges"] - expected).abs() > 0.5 * expected)).sum()
        ),
        "unexpected_category_values": int(sum(
            (~df[c].isin(vals)).sum() for c, vals in config.ALLOWED_VALUES.items()
        )),
    }


def prepare_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned frame into features (ID and target removed) and binary target."""
    y = (df[config.TARGET] == "Yes").astype(int)
    return df[config.FEATURE_COLUMNS].copy(), y


def save_clean(df: pd.DataFrame, path: Path | str = config.CLEAN_DATA_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved cleaned data to %s", path)
    return path
