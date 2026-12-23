"""Automated tests for PV-RCA Counterfactuals, Stability & Confidence."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def test_confidence_bounds_and_unknown_preservation(project_root: Path, diagnoses_payload: dict) -> None:
    cf_df = pd.read_csv(project_root / "results" / "counterfactual_results.csv")
    stab_df = pd.read_csv(project_root / "results" / "stability_experiments.csv")
    cal_df = pd.read_csv(project_root / "results" / "calibration_results.csv")

    assert len(cf_df) == 32
    assert len(stab_df) == 32 * 20

    ev_audit = cal_df[cal_df["record_type"] == "event_audit"]
    assert len(ev_audit) == 32

    for col in ("orig_confidence", "alt_confidence"):
        valid = ev_audit[col].dropna()
        assert valid.between(0.0, 1.0).all()

    # Missing counterfactual values remain NA and never become HIGH confidence
    merged_cf = cf_df.merge(ev_audit, on="event_id")
    unavail = merged_cf[~merged_cf["counterfactual_available"].astype(bool)]
    assert len(unavail) == 5
    assert unavail["orig_confidence"].isna().all()
    assert unavail["alt_confidence"].isna().all()
    assert (unavail["orig_status"] == "UNKNOWN / NEEDS INVESTIGATION").all()
    assert (unavail["alt_status"] == "UNKNOWN / NEEDS INVESTIGATION").all()

    # Conformal Q90 and unit verification flags
    assert abs(float(diagnoses_payload["metadata"]["conformal_q90_abs_residual_pct"]) - 14.406256253912506) < 1e-6
    assert diagnoses_payload["metadata"]["units_verified"] is False


def test_circular_counterfactual_distinction(project_root: Path) -> None:
    cf_df = pd.read_csv(project_root / "results" / "counterfactual_results.csv")
    circ = cf_df[cf_df["counterfactual_validation_status"].isin(["VALID_CIRCULAR", "VALID_CIRCULAR_SENSOR"])]
    assert len(circ) == 9
    assert np.allclose(circ["explained_fraction"].to_numpy(dtype=float), 1.0)

    indep = cf_df[cf_df["counterfactual_validation_status"].isin(["VALID_NON_CIRCULAR", "VALID_NON_CIRCULAR_UNEXPLAINED_DC_TRIP"])]
    assert len(indep) == 18
