"""Automated tests for PV-RCA Anomaly Detection, Consensus & Event Grouping."""

from __future__ import annotations

import pandas as pd


DETECTOR_FLAG_COLS = ("physics_flag", "group_flag", "iforest_flag", "autoencoder_flag")


def test_four_detectors_present(clean_flags_df: pd.DataFrame, injected_flags_df: pd.DataFrame) -> None:
    for col in DETECTOR_FLAG_COLS + ("n_detectors_valid", "anomaly_votes", "is_anomaly"):
        assert col in clean_flags_df.columns
        assert col in injected_flags_df.columns
    for col in DETECTOR_FLAG_COLS:
        assert int(clean_flags_df[col].astype("boolean").fillna(False).sum()) > 0
        assert int(injected_flags_df[col].astype("boolean").fillna(False).sum()) > 0


def test_consensus_vote_logic(clean_flags_df: pd.DataFrame, injected_flags_df: pd.DataFrame) -> None:
    for df, valid_col in ((clean_flags_df, "is_valid_physics"), (injected_flags_df, "is_valid_physics_injected")):
        valid = df[df[valid_col].astype(bool)]
        vote_sum = sum(valid[c].astype("boolean").fillna(False).astype(int) for c in DETECTOR_FLAG_COLS)
        assert (vote_sum == valid["anomaly_votes"]).all()
        assert ((valid["anomaly_votes"] >= 2) == valid["is_anomaly"].astype(bool)).all()
        non_valid = df[~df[valid_col].astype(bool)]
        assert (~non_valid["is_anomaly"].astype(bool)).all()


def test_event_grouping_and_boundaries(clean_events_df: pd.DataFrame, injected_events_df: pd.DataFrame) -> None:
    assert len(clean_events_df) == 57
    assert int((clean_events_df["split"] == "train").sum()) == 43
    assert int((clean_events_df["split"] == "test").sum()) == 14
    assert len(injected_events_df) == 32
    for df in (clean_events_df, injected_events_df):
        assert df["event_id"].is_unique
        assert (df["start_time"] <= df["end_time"]).all()
        assert (df["duration_minutes"] >= 30.0).all()
        expected_dur = (df["end_time"] - df["start_time"]).dt.total_seconds() / 60.0 + 15.0
        assert (df["duration_minutes"] == expected_dur).all()
        assert (df["n_anomalous_points"] >= 2).all()
