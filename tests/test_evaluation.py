"""Automated tests for PV-RCA Phase 3 Evaluation, Ablation & Calibration."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def test_detection_and_attribution_denominators(project_root: Path) -> None:
    det_m = pd.read_csv(project_root / "results" / "detection_metrics.csv")
    attr_m = pd.read_csv(project_root / "results" / "attribution_metrics.csv")

    cons = det_m[(det_m["row_type"] == "overall") & (det_m["detector"] == "consensus")].iloc[0]
    assert int(cons["n_obs_valid_physics"]) == 14872
    assert int(cons["n_total_injections"]) == 70
    assert int(cons["n_matched_1to1"]) == 11
    assert int(cons["n_detected_events_total"]) == 32
    assert int(cons["n_baseline_only_events"]) == 13
    assert int(cons["n_hybrid_baseline_inj_events"]) == 1

    attr_all = attr_m[attr_m["row_type"] == "overall"].iloc[0]
    assert int(attr_all["n_total_injections"]) == 70
    assert int(attr_all["n_matched_events_ge50pct"]) == 11
    assert int(attr_all["top1_correct"]) == 9
    assert int(attr_all["top2_correct"]) == 10

    zero_cats = attr_m[(attr_m["row_type"] == "per_category") & (attr_m["n_matched_events_ge50pct"] == 0)]
    assert len(zero_cats) == 5
    assert zero_cats["top1_accuracy"].isna().all()
    assert zero_cats["top2_accuracy"].isna().all()


def test_calibration_excludes_unmatched_events(project_root: Path) -> None:
    cal_df = pd.read_csv(project_root / "results" / "calibration_results.csv")
    ev_audit = cal_df[cal_df["record_type"] == "event_audit"]
    matched = ev_audit[ev_audit["matched_ge50pct"].astype(bool)]
    unmatched = ev_audit[~ev_audit["matched_ge50pct"].astype(bool)]
    assert len(matched) == 11
    assert len(unmatched) == 21
    assert matched["n_top1_correct"].notna().all()
    assert unmatched["n_top1_correct"].isna().all()

    for var in ("original", "alternative_circular_aware"):
        ov = cal_df[(cal_df["record_type"] == "overall_summary") & (cal_df["confidence_variant"] == var)].iloc[0]
        assert int(ov["n_matched_evaluated"]) == 11
