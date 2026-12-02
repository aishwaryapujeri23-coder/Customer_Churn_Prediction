"""Dataset loading, dimensions, required columns and data-quality handling."""
import pandas as pd

from src import config
from src.data_loader import load_clean
from src.preprocessing import clean_data, consistency_report, validate_schema
import pytest


def test_raw_dataset_loads_with_expected_shape(raw_df):
    assert raw_df.shape == (7043, 21)


def test_required_columns_present_in_order(raw_df):
    assert list(raw_df.columns) == config.RAW_COLUMNS


def test_target_is_binary_yes_no(raw_df):
    assert set(raw_df[config.TARGET].unique()) == {"Yes", "No"}


def test_customer_ids_unique_and_not_a_feature(raw_df):
    assert raw_df[config.ID_COL].is_unique
    assert config.ID_COL not in config.FEATURE_COLUMNS and config.TARGET not in config.FEATURE_COLUMNS


def test_raw_total_charges_has_11_blank_values_all_zero_tenure(raw_df):
    blank = raw_df["TotalCharges"].astype(str).str.strip() == ""
    assert blank.sum() == 11
    assert (raw_df.loc[blank, "tenure"] == 0).all()


def test_missing_columns_raise(raw_df):
    with pytest.raises(ValueError):
        validate_schema(raw_df.drop(columns=["Contract"]))


def test_clean_data_handles_blank_total_charges_without_dropping_rows(raw_df):
    clean = clean_data(raw_df)
    assert len(clean) == len(raw_df)
    assert clean["TotalCharges"].notna().all()
    assert pd.api.types.is_float_dtype(clean["TotalCharges"])
    zero = clean["tenure"] == 0
    assert zero.sum() == 11 and (clean.loc[zero, "TotalCharges"] == 0).all()


def test_clean_data_does_not_modify_input(raw_df):
    before = raw_df.copy()
    clean_data(raw_df)
    pd.testing.assert_frame_equal(before, raw_df)


def test_consistency_report_has_no_hard_violations(clean_df):
    report = consistency_report(clean_df)
    hard = {k: v for k, v in report.items() if k != "total_differs_from_tenure_x_monthly_by_over_50pct"}
    assert all(v == 0 for v in hard.values()), hard


def test_saved_clean_file_matches_pipeline_output(clean_df):
    pd.testing.assert_frame_equal(load_clean().reset_index(drop=True), clean_df.reset_index(drop=True),
                                  check_dtype=False)
