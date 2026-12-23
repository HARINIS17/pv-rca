"""Automated tests for PV-RCA Stage 1-2 Data Integrity."""

from __future__ import annotations

import pandas as pd


def test_required_columns_present(merged_df: pd.DataFrame, agg_df: pd.DataFrame, features_df: pd.DataFrame) -> None:
    expected_merged = {
        "timestamp",
        "plant_id",
        "inverter_id",
        "dc_power_raw",
        "dc_power_scaled",
        "ac_power",
        "ambient_temp",
        "module_temp",
        "irradiation",
        "weather_missing",
        "dt_minutes",
        "is_daytime",
    }
    expected_feat = expected_merged | {
        "split",
        "expected_dc",
        "residual",
        "power_loss",
        "is_valid_physics",
        "residual_pct",
        "performance_ratio",
        "dc_ramp_rate_per_hr",
    }
    assert expected_merged.issubset(set(merged_df.columns))
    assert {"timestamp", "n_inverters", "dc_power_scaled", "ac_power", "irradiation", "module_temp"}.issubset(set(agg_df.columns))
    assert expected_feat.issubset(set(features_df.columns))


def test_timestamps_and_dimensions(merged_df: pd.DataFrame, agg_df: pd.DataFrame, features_df: pd.DataFrame) -> None:
    assert pd.api.types.is_datetime64_any_dtype(merged_df["timestamp"])
    assert pd.api.types.is_datetime64_any_dtype(agg_df["timestamp"])
    assert len(merged_df) == 68778
    assert len(features_df) == 68778
    assert len(agg_df) == 3158
    assert merged_df["inverter_id"].nunique() == 22


def test_no_duplicate_keys(merged_df: pd.DataFrame, agg_df: pd.DataFrame, features_df: pd.DataFrame) -> None:
    assert int(merged_df.duplicated(subset=["timestamp", "inverter_id"]).sum()) == 0
    assert int(agg_df.duplicated(subset=["timestamp"]).sum()) == 0
    assert int(features_df.duplicated(subset=["timestamp", "inverter_id"]).sum()) == 0


def test_missing_values_handled_safely(features_df: pd.DataFrame) -> None:
    assert int(features_df["weather_missing"].sum()) == 4
    non_valid = features_df[~features_df["is_valid_physics"].astype(bool)]
    assert non_valid["residual_pct"].isna().all()
    assert int(features_df["dc_ramp_rate_per_hr"].isna().sum()) == 354
    assert int(features_df[features_df["split"] == "train"]["is_valid_physics"].sum()) == 20556
    assert int(features_df[features_df["split"] == "test"]["is_valid_physics"].sum()) == 14872
