"""Phase 2 - Step 5: Counterfactual Validation, Confidence Estimation, and Final Diagnosis.

Reads Phase 1 clean training data (data/clean/features.csv) and Phase 2 Steps 2-4
label-free outputs (data/injected/injected_detector_flags.csv,
data/injected/injected_events.csv, results/fingerprints.csv,
results/ranked_causes.csv) without accessing test_set_labels.csv or modifying any
upstream Phase 1 / Phase 2 artifacts.

Implements:
  - Part A: Cause-specific counterfactual power restoration & explained fraction
  - Part B: 20-run deterministic ranking stability under +/-10% threshold & +/-15m shift
  - Part C: Conformal abnormality check against clean-training Q90 |residual_pct|
  - Part D: Normalized top-1 to top-2 ranking margin in [0, 1]
  - Part E: Composite confidence (0.4*stability + 0.3*explained_fraction + 0.3*margin)
  - Part F: Decision status (HIGH, MEDIUM, UNKNOWN / NEEDS INVESTIGATION)
  - Part G: Maintenance recommendations & unverified-unit-safe priority

Saves:
  - results/diagnoses.json
  - results/counterfactual_results.csv
  - results/stability_experiments.csv
  - results/confidence_summary.txt
  - results/phase2_final_validation.txt
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd


FORBIDDEN_LABEL_COLUMNS = frozenset(
    {"is_injected", "injected_injection_id", "injected_fault_type", "injection_id", "fault_type"}
)

MAINTENANCE_RECOMMENDATIONS: dict[str, str] = {
    "Soiling": "Schedule panel cleaning.",
    "Partial_Shading": "Inspect for obstructions.",
    "Inverter_Fault": "Inspect inverter and derating logs.",
    "String_Module_Degradation": "Run string I-V curve testing.",
    "Sensor_Fault": "Calibrate the irradiance sensor.",
    "Grid_Curtailment": "Confirm dispatch limits.",
    "Environmental_Transient": "Monitor for recurrence.",
    "UNKNOWN": "Manual site investigation.",
}


@dataclass(frozen=True)
class ConfidenceConfig:
    """Configurable paths, seeds, weights, and thresholds for Phase 2 Step 5."""

    project_root: Path = Path(__file__).resolve().parent.parent
    random_seed: int = 42
    n_stability_runs: int = 20
    threshold_perturb_frac: float = 0.10
    step_minutes: float = 15.0

    # Phase 1 physics constants (from src/02_features.py)
    gamma_per_c: float = -0.004
    ref_temp_c: float = 25.0
    ref_irradiance: float = 1.0

    # Conformal & margin settings
    conformal_quantile: float = 0.90
    conformal_quantile_method: str = "linear"
    margin_epsilon: float = 1e-12
    denom_epsilon: float = 1e-6

    # Confidence component weights (explicit design choice)
    weight_stability: float = 0.40
    weight_explained: float = 0.30
    weight_margin: float = 0.30

    # Decision status thresholds
    high_conf_threshold: float = 0.60
    medium_conf_threshold: float = 0.40
    min_explained_threshold: float = 0.30

    @property
    def src_dir(self) -> Path:
        return self.project_root / "src"

    @property
    def clean_features_path(self) -> Path:
        return self.project_root / "data" / "clean" / "features.csv"

    @property
    def clean_flags_path(self) -> Path:
        return self.project_root / "data" / "clean" / "detector_flags.csv"

    @property
    def clean_events_path(self) -> Path:
        return self.project_root / "data" / "clean" / "events.csv"

    @property
    def injected_data_path(self) -> Path:
        return self.project_root / "data" / "injected" / "injected_test_data.csv"

    @property
    def labels_path(self) -> Path:
        return self.project_root / "data" / "injected" / "test_set_labels.csv"

    @property
    def injected_flags_path(self) -> Path:
        return self.project_root / "data" / "injected" / "injected_detector_flags.csv"

    @property
    def injected_events_path(self) -> Path:
        return self.project_root / "data" / "injected" / "injected_events.csv"

    @property
    def fingerprints_path(self) -> Path:
        return self.project_root / "results" / "fingerprints.csv"

    @property
    def ranked_causes_path(self) -> Path:
        return self.project_root / "results" / "ranked_causes.csv"

    @property
    def knowledge_graph_path(self) -> Path:
        return self.project_root / "results" / "knowledge_graph.graphml"

    @property
    def rootcause_validation_path(self) -> Path:
        return self.project_root / "results" / "rootcause_validation.txt"

    @property
    def out_diagnoses_path(self) -> Path:
        return self.project_root / "results" / "diagnoses.json"

    @property
    def out_counterfactual_path(self) -> Path:
        return self.project_root / "results" / "counterfactual_results.csv"

    @property
    def out_stability_path(self) -> Path:
        return self.project_root / "results" / "stability_experiments.csv"

    @property
    def out_summary_path(self) -> Path:
        return self.project_root / "results" / "confidence_summary.txt"

    @property
    def out_validation_path(self) -> Path:
        return self.project_root / "results" / "phase2_final_validation.txt"


def load_module(path: Path, mod_name: str):
    """Dynamically load an existing src module without modifying it."""
    if not path.exists():
        raise FileNotFoundError(f"Required module not found: {path}")
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    """Return SHA-256 hex digest of a file without parsing its contents."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_no_label_columns(df: pd.DataFrame, source_name: str) -> None:
    """Guard against accidental presence or usage of injection ground-truth labels."""
    found = FORBIDDEN_LABEL_COLUMNS.intersection(df.columns)
    if found:
        raise ValueError(
            f"Forbidden ground-truth label columns found in {source_name}: {sorted(found)}"
        )


def _clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def compute_clean_training_baselines(
    train_vp: pd.DataFrame, cfg: ConfidenceConfig
) -> dict[str, object]:
    """Estimate all counterfactual and conformal baselines strictly from clean training data."""
    factor = (train_vp["irradiation"] / cfg.ref_irradiance) * (
        1.0 + cfg.gamma_per_c * (train_vp["module_temp"] - cfg.ref_temp_c)
    )
    fit_mask = (factor > 0.0) & train_vp["dc_power_scaled"].notna() & (train_vp["dc_power_scaled"] > 0.0)
    p_stc_median = float((train_vp.loc[fit_mask, "dc_power_scaled"] / factor.loc[fit_mask]).median())

    pr_median = float(train_vp["performance_ratio"].dropna().median())
    acdc_valid = train_vp.loc[train_vp["dc_power_scaled"] > 0.0, "ac_dc_ratio"].dropna()
    acdc_median = float(acdc_valid.median())

    abs_res_pct = train_vp["residual_pct"].dropna().abs()
    q90_abs_res_pct = float(
        abs_res_pct.quantile(cfg.conformal_quantile, interpolation=cfg.conformal_quantile_method)
    )

    tod_irr_median = train_vp.groupby("tod")["irradiation"].median().to_dict()
    global_irr_median = float(train_vp["irradiation"].dropna().median())

    return {
        "n_train_valid_physics": int(len(train_vp)),
        "p_stc_median": p_stc_median,
        "pr_median": pr_median,
        "ac_dc_median": acdc_median,
        "q90_abs_res_pct": q90_abs_res_pct,
        "tod_irr_median": tod_irr_median,
        "global_irr_median": global_irr_median,
    }


def evaluate_counterfactual(
    event_id: str,
    top_cause: str,
    obs: pd.DataFrame,
    baselines: dict[str, object],
    cfg: ConfidenceConfig,
) -> dict[str, object]:
    """Construct cause-specific counterfactual scenario and compute explained fraction."""
    if obs.empty:
        raise ValueError(f"No observations found for event {event_id}.")

    p_stc = float(baselines["p_stc_median"])
    pr_med = float(baselines["pr_median"])
    acdc_med = float(baselines["ac_dc_median"])
    tod_irr_med: dict[str, float] = baselines["tod_irr_median"]  # type: ignore[assignment]
    global_irr_med = float(baselines["global_irr_median"])

    dc_obs = obs["dc_power_injected"].to_numpy(dtype=float)
    ac_obs = obs["ac_power_injected"].to_numpy(dtype=float)
    exp_dc_obs = obs["expected_dc_injected"].to_numpy(dtype=float)
    tmod_obs = obs["module_temp"].to_numpy(dtype=float)
    temp_factor = 1.0 + cfg.gamma_per_c * (tmod_obs - cfg.ref_temp_c)

    if top_cause == "Soiling":
        method = "restore_median_clean_training_performance_ratio"
        base_val = pr_med
        p_actual = float(np.mean(ac_obs))
        p_expected = float(np.mean(exp_dc_obs * pr_med))
        p_cf = float(np.mean(exp_dc_obs * pr_med))
        limitation = (
            "Near-circular restoration: performance_ratio = ac_power / expected_dc, so restoring "
            "PR to clean training median sets counterfactual AC power equal to baseline expected AC."
        )
        available = True
        status = "VALID_CIRCULAR"

    elif top_cause in {"Partial_Shading", "String_Module_Degradation"}:
        method = "restore_physics_based_expected_dc_power"
        base_val = float(np.mean(exp_dc_obs))
        p_actual = float(np.mean(dc_obs))
        p_expected = float(np.mean(exp_dc_obs))
        p_cf = float(np.mean(exp_dc_obs))
        limitation = (
            "Mathematically circular restoration: counterfactual DC power is set directly to "
            "physics-based expected_dc, yielding explained_fraction = 1.0 whenever P_expected > P_actual; "
            "constitutes an accounting consistency check rather than independent causal proof."
        )
        available = True
        status = "VALID_CIRCULAR"

    elif top_cause in {"Inverter_Fault", "Grid_Curtailment"}:
        method = "restore_median_clean_training_ac_dc_ratio"
        base_val = acdc_med
        p_actual = float(np.mean(ac_obs))
        p_expected = float(np.mean(exp_dc_obs * acdc_med))
        p_cf = float(np.mean(dc_obs * acdc_med))

        all_dc_zero = bool(np.all(dc_obs <= 0.0))
        if all_dc_zero:
            limitation = (
                "AC/DC ratio is undefined throughout the event because dc_power_injected == 0 "
                "for all observations; counterfactual restoration is unavailable."
            )
            available = False
            status = "UNAVAILABLE_ZERO_DC"
        elif np.mean(dc_obs) < 0.25 * np.mean(exp_dc_obs):
            limitation = (
                "Non-circular AC/DC restoration keeps DC power unchanged; during a DC+AC inverter trip "
                "(mean DC near zero), restoring AC/DC ratio alone does not explain the DC-side shutdown."
            )
            available = True
            status = "VALID_NON_CIRCULAR_UNEXPLAINED_DC_TRIP"
        else:
            limitation = (
                "Non-circular restoration: keeps measured DC power unchanged and restores AC/DC "
                "conversion ratio to clean training median; high explained fraction supports AC-stage loss "
                "but does not alone prove causation."
            )
            available = True
            status = "VALID_NON_CIRCULAR"

    elif top_cause == "Sensor_Fault":
        method = "restore_model_corrected_irradiance"
        valid_tf = temp_factor > cfg.denom_epsilon
        if not np.all(valid_tf):
            irr_corr = np.full_like(dc_obs, np.nan)
        else:
            irr_corr = np.maximum(dc_obs / (p_stc * temp_factor), 0.0)
        base_val = float(np.nanmean(irr_corr))
        p_actual = float(np.mean(dc_obs))
        p_expected = float(np.mean(exp_dc_obs))
        # Corrected expected DC under model-inverted irradiance equals observed dc_obs
        p_expected_corrected = float(np.mean(p_stc * (irr_corr / cfg.ref_irradiance) * temp_factor))
        # Apparent loss explained = (apparent_loss - corrected_loss) = (P_expected - P_expected_corrected)
        # Express equivalently in P_cf form: P_cf = P_actual + (P_expected - P_expected_corrected)
        p_cf = p_actual + (p_expected - p_expected_corrected)
        limitation = (
            "Mathematically circular when DC power is used to invert irradiance; furthermore, when "
            "observed DC exceeds sensor-expected DC (P_expected - P_actual <= 0), there is no positive "
            "power loss to explain so counterfactual validation is unavailable."
        )
        available = True
        status = "VALID_CIRCULAR_SENSOR"

    elif top_cause == "Environmental_Transient":
        method = "restore_clean_training_tod_median_irradiance"
        irr_clean = obs["tod"].map(tod_irr_med).fillna(global_irr_med).to_numpy(dtype=float)
        base_val = float(np.mean(irr_clean))
        p_actual = float(np.mean(dc_obs))
        p_expected = float(np.mean(exp_dc_obs))
        p_cf = float(np.mean(p_stc * (irr_clean / cfg.ref_irradiance) * temp_factor))
        limitation = (
            "Weather-driven transients reflect real irradiance changes rather than equipment loss; "
            "clean time-of-day irradiance counterfactual may be physically invalid if cloud-induced "
            "irradiance differs from training climatology or no power deficit exists."
        )
        available = True
        status = "VALID_CLIMATOLOGY"

    else:
        raise ValueError(f"Unknown cause for counterfactual: {top_cause}")

    observed_loss = float(p_expected - p_actual)
    if not available:
        explained_fraction = np.nan
        p_cf_out = np.nan
    elif observed_loss <= cfg.denom_epsilon:
        available = False
        explained_fraction = np.nan
        p_cf_out = p_cf if np.isfinite(p_cf) else np.nan
        status = "UNAVAILABLE_NONPOSITIVE_LOSS_DENOMINATOR"
        limitation = (
            f"{limitation} Observed loss denominator (P_expected - P_actual = {observed_loss:.4f}) "
            "is zero or negative; explained fraction preserved as NA."
        )
    elif (not np.isfinite(p_cf)) or (p_cf < -1e-6):
        available = False
        explained_fraction = np.nan
        p_cf_out = np.nan
        status = "INVALID_COUNTERFACTUAL_POWER"
    else:
        raw_ef = (p_cf - p_actual) / observed_loss
        if not np.isfinite(raw_ef):
            available = False
            explained_fraction = np.nan
            p_cf_out = np.nan
            status = "INVALID_NONFINITE_EXPLAINED_FRACTION"
        else:
            explained_fraction = _clamp01(raw_ef)
            p_cf_out = float(p_cf)

    return {
        "event_id": event_id,
        "top_ranked_cause": top_cause,
        "baseline_method": method,
        "baseline_value": base_val,
        "actual_power": p_actual,
        "expected_power": p_expected,
        "counterfactual_power": p_cf_out,
        "observed_power_loss": observed_loss,
        "explained_fraction": explained_fraction,
        "counterfactual_available": available,
        "counterfactual_validation_status": status,
        "limitations": limitation,
    }


def evaluate_perturbed_signature_rules(
    fp_row: pd.Series, mult: dict[str, float], rc_mod
) -> dict[str, list]:
    """Evaluate signature rules with +/-10% perturbed thresholds for stability testing."""
    RuleEval = rc_mod.RuleEval

    dc_dir = str(fp_row["dc_power_direction"])
    ac_dir = str(fp_row["ac_power_direction"])
    pr_dir = str(fp_row["performance_ratio_direction"])
    irr_dir = str(fp_row["irradiance_direction"])
    temp_dir = str(fp_row["module_temp_direction"])
    acdc_dir = str(fp_row["ac_dc_ratio_direction"]) if pd.notna(fp_row["ac_dc_ratio_direction"]) else "NA"
    res_dir = str(fp_row["irr_power_consistency_direction"])

    dc_min = float(fp_row["dc_power_min"])
    dc_pct = float(fp_row["dc_power_pct_dev"])
    ac_min = float(fp_row["ac_power_min"])
    ac_max = float(fp_row["ac_power_max"])
    ac_span = ac_max - ac_min
    ac_pct = float(fp_row["ac_power_pct_dev"])
    pr_pct = float(fp_row["performance_ratio_pct_dev"])
    irr_cv = float(fp_row["irradiance_cv"]) if pd.notna(fp_row["irradiance_cv"]) else 0.0
    res_mean = float(fp_row["irr_power_consistency_mean"])
    res_min = float(fp_row["irr_power_consistency_min"])
    res_abs_dev = float(fp_row["irr_power_consistency_abs_dev"])
    slope_abs = abs(float(fp_row["residual_slope_pct_per_hr"]))
    recovery = float(fp_row["residual_in_event_recovery_frac"])
    shape = str(fp_row["event_shape"])
    dur = float(fp_row["duration_minutes"])
    n_obs = int(fp_row["n_observations"])
    ramp_abs_max = float(fp_row["dc_ramp_rate_abs_max"])
    acdc_avail = acdc_dir != "NA"
    acdc_pct = float(fp_row["ac_dc_ratio_pct_dev"]) if acdc_avail else np.nan
    first_onset = str(fp_row["first_deviating_signal"]) if pd.notna(fp_row["first_deviating_signal"]) else ""

    t_ac_span = 5.0 * mult["ac_span"]
    t_res_deep_trip = -80.0 * mult["res_deep_trip"]
    t_res_partial_floor = -75.0 * mult["res_partial_floor"]
    t_res_mild_low = -28.0 * mult["res_mild_low"]
    t_res_mild_mid = -45.0 * mult["res_mild_mid"]
    t_res_shad_low = -55.0 * mult["res_shad_low"]
    t_res_abs_dev = -15.0 * mult["res_abs_dev"]
    t_acdc_drop = -10.0 * mult["acdc_drop"]
    t_curt_res = 10.0 * mult["curt_res"]
    t_env_ramp = 500.0 * mult["env_ramp"]
    t_rec = 0.30 * mult["recovery"]
    t_dur_sust = 60.0 * mult["dur_sust"]

    ac_flat_cap = (ac_span <= t_ac_span) and (ac_min > 0.0)
    full_trip_zero = (dc_min <= 1.0) and (ac_min <= 1.0) and (res_min <= t_res_deep_trip)
    power_near_baseline = (dc_dir == "unchanged") and (ac_dir == "unchanged")
    opposite_irr_res = (
        (irr_dir == "negative" and res_dir == "positive" and pr_dir == "positive")
        or (irr_dir == "positive" and res_dir == "negative" and pr_dir == "negative")
    )

    rules: dict[str, list] = {
        "Soiling": [
            RuleEval("SOIL_R1", "", 2.0, True, 1.0 if (t_res_mild_low <= res_mean <= -3.0) else (0.3 if (t_res_mild_mid <= res_mean < t_res_mild_low) else 0.0), ""),
            RuleEval("SOIL_R2", "", 1.5, True, 1.0 if (dc_dir == "negative" and ac_dir == "negative") else 0.0, ""),
            RuleEval("SOIL_R3", "", 1.5, acdc_avail, 1.0 if acdc_dir == "unchanged" else 0.0, ""),
            RuleEval("SOIL_R4", "", 1.5, True, 1.0 if dc_min > 1.0 else 0.0, ""),
            RuleEval("SOIL_R5", "", 1.5, True, 1.0 if (dur >= t_dur_sust and shape == "GRADUAL" and recovery < t_rec) else (0.5 if (dur >= t_dur_sust and shape == "STEP" and recovery < t_rec and res_mean >= t_res_mild_low) else 0.0), ""),
        ],
        "Partial_Shading": [
            RuleEval("SHAD_R1", "", 2.0, True, 1.0 if (res_abs_dev <= t_res_abs_dev and pr_dir == "negative" and res_mean > t_res_partial_floor) else (0.4 if (res_abs_dev <= t_res_abs_dev and pr_dir == "negative") else 0.0), ""),
            RuleEval("SHAD_R2", "", 1.5, True, 1.0 if (dc_dir == "negative" and ac_dir == "negative") else (0.5 if res_mean <= -20.0 and ac_dir == "negative" else 0.0), ""),
            RuleEval("SHAD_R3", "", 1.5, acdc_avail, 1.0 if acdc_dir == "unchanged" else 0.0, ""),
            RuleEval("SHAD_R4", "", 1.5, True, 1.0 if (t_res_shad_low <= res_mean <= t_res_abs_dev and dc_min > 1.0) else 0.0, ""),
            RuleEval("SHAD_R5", "", 1.0, True, 1.0 if (dur <= 120.0 * mult["dur_shad"] and shape in {"STEP", "TRANSIENT"}) else 0.0, ""),
        ],
        "Inverter_Fault": [
            RuleEval("INV_R1", "", 2.5, True, 1.0 if (full_trip_zero or (acdc_avail and acdc_dir == "negative" and not ac_flat_cap)) else 0.0, ""),
            RuleEval("INV_R2", "", 2.0, True, 1.0 if (ac_pct <= -50.0 * mult["sev_loss"] or ac_min <= 1.0) else (0.5 if ac_dir == "negative" and not ac_flat_cap else 0.0), ""),
            RuleEval("INV_R3", "", 1.5, True, 1.0 if pr_pct <= -50.0 * mult["sev_loss"] else (0.5 if pr_dir == "negative" else 0.0), ""),
            RuleEval("INV_R4", "", 1.5, True, 0.0 if ac_flat_cap else 1.0, ""),
            RuleEval("INV_R5", "", 1.0, True, 1.0 if ("ac_dc_ratio" in first_onset or (full_trip_zero and "dc_power" in first_onset)) else 0.0, ""),
        ],
        "String_Module_Degradation": [
            RuleEval("STR_R1", "", 2.0, True, 1.0 if (dc_dir == "negative" and ac_dir == "negative") else 0.0, ""),
            RuleEval("STR_R2", "", 2.0, True, 1.0 if (res_abs_dev <= t_res_abs_dev and pr_dir == "negative" and res_mean > t_res_partial_floor) else (0.4 if (res_abs_dev <= t_res_abs_dev and pr_dir == "negative") else 0.0), ""),
            RuleEval("STR_R3", "", 1.5, acdc_avail, 1.0 if acdc_dir == "unchanged" else 0.0, ""),
            RuleEval("STR_R4", "", 1.5, True, 1.0 if (dur >= t_dur_sust and n_obs >= 4 and shape in {"STEP", "GRADUAL"} and recovery < 0.35 * mult["recovery"]) else 0.0, ""),
            RuleEval("STR_R5", "", 2.0, True, 1.0 if (dc_min > 1.0 and res_mean > t_res_partial_floor) else 0.0, ""),
        ],
        "Sensor_Fault": [
            RuleEval("SENS_R1", "", 2.5, True, 1.0 if power_near_baseline else (0.4 if (abs(dc_pct) < 12.0 and abs(ac_pct) < 12.0 and acdc_dir == "unchanged") else 0.0), ""),
            RuleEval("SENS_R2", "", 2.0, True, 1.0 if (irr_dir != "unchanged" and temp_dir != "unchanged") else (0.7 if (irr_dir != "unchanged" or temp_dir != "unchanged") else 0.0), ""),
            RuleEval("SENS_R3", "", 2.0, True, 1.0 if opposite_irr_res else 0.0, ""),
            RuleEval("SENS_R4", "", 1.5, acdc_avail, 1.0 if acdc_dir == "unchanged" else 0.0, ""),
        ],
        "Grid_Curtailment": [
            RuleEval("CURT_R1", "", 2.5, acdc_avail, 1.0 if (acdc_dir == "negative" and acdc_pct <= t_acdc_drop) else 0.0, ""),
            RuleEval("CURT_R2", "", 2.0, True, 1.0 if (dc_dir in {"positive", "unchanged"} and dc_min > 1.0) else 0.0, ""),
            RuleEval("CURT_R3", "", 1.5, True, 1.0 if abs(res_mean) <= t_curt_res else (0.4 if abs(res_mean) <= 18.0 * mult["curt_res"] else 0.0), ""),
            RuleEval("CURT_R4", "", 2.0, True, 1.0 if ac_flat_cap else (0.3 if ac_dir == "negative" and dc_dir != "negative" else 0.0), ""),
            RuleEval("CURT_R5", "", 1.0, True, 1.0 if ("ac_dc_ratio" in first_onset and "performance_ratio" in first_onset) else 0.0, ""),
        ],
        "Environmental_Transient": [
            RuleEval("ENV_R1", "", 2.0, True, 1.0 if (shape == "TRANSIENT" or recovery >= t_rec) else (0.6 if dur <= 45.0 else 0.0), ""),
            RuleEval("ENV_R2", "", 2.0, True, 1.0 if ((irr_dir != "unchanged" or temp_dir != "unchanged") and irr_cv >= 0.10) else (0.6 if (irr_dir != "unchanged" or temp_dir != "unchanged" or irr_cv >= 0.15) else 0.0), ""),
            RuleEval("ENV_R3", "", 1.5, acdc_avail, 1.0 if (acdc_dir == "unchanged" and not power_near_baseline and ramp_abs_max >= t_env_ramp) else (0.4 if (acdc_dir == "unchanged" and abs(res_mean) < t_curt_res) else 0.0), ""),
            RuleEval("ENV_R4", "", 1.5, True, 1.0 if (res_mean > -30.0 * mult["env_outage"] and dc_min > 1.0 and not opposite_irr_res) else 0.0, ""),
            RuleEval("ENV_R5", "", 1.0, True, 1.0 if ("module_temp" in first_onset or "irradiance" in first_onset or slope_abs >= 20.0) else 0.0, ""),
        ],
    }
    return rules


def run_stability_experiments(
    fp_row: pd.Series,
    orig_top1: str,
    flags_df: pd.DataFrame,
    tod_baselines: dict[str, pd.DataFrame],
    global_baselines: dict[str, tuple[float, float]],
    fp_mod,
    rc_mod,
    fp_cfg,
    rc_cfg,
    rng: np.random.Generator,
    cfg: ConfidenceConfig,
) -> tuple[float, list[dict[str, object]]]:
    """Run 20 deterministic perturbation experiments for one event."""
    thresh_keys = (
        "ac_span",
        "res_deep_trip",
        "res_partial_floor",
        "res_mild_low",
        "res_mild_mid",
        "res_shad_low",
        "res_abs_dev",
        "acdc_drop",
        "curt_res",
        "env_ramp",
        "recovery",
        "dur_sust",
        "dur_shad",
        "sev_loss",
        "env_outage",
    )
    orig_st = pd.Timestamp(fp_row["start_time"])
    orig_et = pd.Timestamp(fp_row["end_time"])
    inv_id = str(fp_row["inverter_id"])

    exp_rows: list[dict[str, object]] = []
    retained_count = 0

    for run_id in range(1, cfg.n_stability_runs + 1):
        mult = {k: float(rng.uniform(1.0 - cfg.threshold_perturb_frac, 1.0 + cfg.threshold_perturb_frac)) for k in thresh_keys}
        shift_dir = -1 if (run_id % 2 == 1) else 1
        shift_min = int(shift_dir * cfg.step_minutes)
        s_st = orig_st + pd.Timedelta(minutes=shift_min)
        s_et = orig_et + pd.Timedelta(minutes=shift_min)

        shifted_obs = flags_df[
            (flags_df["inverter_id"] == inv_id)
            & (flags_df["timestamp"] >= s_st)
            & (flags_df["timestamp"] <= s_et)
            & (flags_df["is_valid_physics_injected"].astype(bool))
        ].sort_values("timestamp")

        if shifted_obs.empty:
            shifted_obs = flags_df[
                (flags_df["inverter_id"] == inv_id)
                & (flags_df["timestamp"] >= orig_st)
                & (flags_df["timestamp"] <= orig_et)
                & (flags_df["is_valid_physics_injected"].astype(bool))
            ].sort_values("timestamp")
            s_st, s_et = orig_st, orig_et
            shift_min = 0

        shifted_ev_row = pd.Series(
            {
                "event_id": fp_row["event_id"],
                "inverter_id": inv_id,
                "split": fp_row["split"],
                "start_time": s_st,
                "end_time": s_et,
                "duration_minutes": float((s_et - s_st).total_seconds() / 60.0 + cfg.step_minutes),
                "n_anomalous_points": int(shifted_obs["is_anomaly"].sum()),
            }
        )
        shifted_fp = pd.Series(
            fp_mod.fingerprint_single_event(
                event_row=shifted_ev_row,
                event_obs=shifted_obs,
                tod_baselines=tod_baselines,
                global_baselines=global_baselines,
                cfg=fp_cfg,
            )
        )
        granger_res = rc_mod.run_event_granger_tests(shifted_fp, flags_df, rc_cfg)
        pert_rules = evaluate_perturbed_signature_rules(shifted_fp, mult, rc_mod)

        scored: list[tuple[float, float, str, bool]] = []
        for cause in rc_mod.CAUSES:
            evals = pert_rules[cause]
            app = [e for e in evals if e.applicable]
            tot_w = float(sum(e.weight for e in app))
            sat_w = float(sum(e.weight * e.satisfaction for e in app))
            sig_s = _clamp01(sat_w / tot_w) if tot_w > 0.0 else 0.0
            g_s, g_av, _ = rc_mod.compute_cause_granger_evidence(cause, granger_res)
            fin_s = _clamp01(rc_cfg.signature_weight * sig_s + rc_cfg.granger_weight * g_s) if g_av else sig_s
            scored.append((fin_s, sig_s, cause, g_av))

        scored.sort(key=lambda x: (-x[0], -x[1], x[2]))
        p_top1 = scored[0][2]
        retained = p_top1 == orig_top1
        if retained:
            retained_count += 1

        exp_rows.append(
            {
                "event_id": str(fp_row["event_id"]),
                "run_id": run_id,
                "window_shift_minutes": shift_min,
                "shifted_start_time": s_st,
                "shifted_end_time": s_et,
                "n_shifted_valid_obs": int(len(shifted_obs)),
                "original_top1_cause": orig_top1,
                "perturbed_top1_cause": p_top1,
                "retained_top1": retained,
                "perturbed_top1_score": scored[0][0],
                "perturbed_top2_cause": scored[1][2],
                "perturbed_top2_score": scored[1][0],
                "granger_available_top1": scored[0][3],
                "threshold_multipliers_json": json.dumps({k: round(v, 5) for k, v in mult.items()}, sort_keys=True),
            }
        )

    stability = float(retained_count) / float(cfg.n_stability_runs)
    return stability, exp_rows


def build_confidence_summary(
    diagnoses: list[dict[str, object]],
    cf_df: pd.DataFrame,
    stab_df: pd.DataFrame,
    baselines: dict[str, object],
    cfg: ConfidenceConfig,
) -> str:
    """Create human-readable Phase 2 Step 5 summary report."""
    status_counts = pd.Series([d["final_status"] for d in diagnoses]).value_counts().to_dict()
    top1_counts = pd.Series([d["top1_cause"] for d in diagnoses]).value_counts().to_dict()
    abn_counts = pd.Series([d["conformal_abnormality"]["is_clearly_abnormal"] for d in diagnoses]).value_counts().to_dict()

    valid_ef = cf_df["explained_fraction"].dropna()
    valid_conf = pd.Series([d["confidence_score"] for d in diagnoses if d["confidence_score"] is not None], dtype=float)
    stab_by_ev = stab_df.groupby("event_id")["retained_top1"].mean()

    unknown_lines = []
    for d in diagnoses:
        if d["final_status"] == "UNKNOWN / NEEDS INVESTIGATION":
            unknown_lines.append(
                f"  {d['event_id']} (top1={d['top1_cause']}): conf={d['confidence_score']}, "
                f"ef={d['explained_fraction']}, stab={d['ranking_stability']:.2f}, "
                f"cf_status={d['counterfactual_validation_status']}"
            )

    lines = [
        "=" * 94,
        "PV-RCA PHASE 2 STEP 5 - COUNTERFACTUAL, STABILITY & CONFIDENCE SUMMARY",
        "=" * 94,
        f"Clean training rows used:     {baselines['n_train_valid_physics']} (split=='train' & is_valid_physics)",
        f"Clean P_STC (median ratio):   {baselines['p_stc_median']:.4f} (unverified W vs kW scale)",
        f"Clean median PR / AC-DC:      {baselines['pr_median']:.6f} / {baselines['ac_dc_median']:.6f}",
        f"Conformal Q90 |residual_pct|: {baselines['q90_abs_res_pct']:.4f}% (method='{cfg.conformal_quantile_method}')",
        f"Stability seed & runs:        seed={cfg.random_seed}, runs_per_event={cfg.n_stability_runs} (+/-10% thresh, +/-15m shift)",
        f"Confidence weighting design:  {cfg.weight_stability:.1f}*Stability + {cfg.weight_explained:.1f}*Explained + {cfg.weight_margin:.1f}*NormMargin",
        "",
        "1. FINAL DECISION STATUS DISTRIBUTION (32 EVENTS)",
        f"  Status counts:                {status_counts}",
        f"  Top-1 cause distribution:     {top1_counts}",
        f"  Clearly abnormal (|res|>Q90): {abn_counts}",
        "",
        "2. COMPONENT DISTRIBUTIONS",
        f"  Counterfactual available:     {int(cf_df['counterfactual_available'].sum())}/32 "
        f"(unavailable={int((~cf_df['counterfactual_available']).sum())}/32)",
        f"  Explained fraction (valid):   min={valid_ef.min():.4f}, median={valid_ef.median():.4f}, max={valid_ef.max():.4f}",
        f"  Ranking stability (20 runs):  min={stab_by_ev.min():.4f}, median={stab_by_ev.median():.4f}, max={stab_by_ev.max():.4f}",
        f"  Confidence score (valid):     n={len(valid_conf)}/32, min={valid_conf.min():.4f}, "
        f"median={valid_conf.median():.4f}, max={valid_conf.max():.4f}",
        "",
        "3. UNKNOWN / NEEDS INVESTIGATION EVENTS",
        *(unknown_lines if unknown_lines else ["  None."]),
        "",
        "4. SCIENTIFIC LIMITATIONS & UNIT NOTES",
        "  - Energy loss and priority use raw dc_power_scaled*hour (or ac_power*hour) units and are",
        "    explicitly flagged as UNVERIFIED (not confirmed kWh) per Phase 1 header inspection.",
        "  - Partial_Shading, String_Module_Degradation, Soiling, and Sensor_Fault counterfactuals are",
        "    mathematically circular or near-circular and act as physical consistency checks only.",
        "  - Grid_Curtailment and Inverter_Fault AC/DC restorations are non-circular; full zero-DC",
        "    inverter trips yield explained_fraction ~ 0 (or NA when DC==0 throughout), conservatively",
        "    flagging them as UNKNOWN / NEEDS INVESTIGATION rather than overclaiming confidence.",
        "=" * 94,
    ]
    return "\n".join(lines) + "\n"


def run_validation_and_audits(
    diagnoses: list[dict[str, object]],
    cf_df: pd.DataFrame,
    stab_df: pd.DataFrame,
    fp_df: pd.DataFrame,
    ranked_df: pd.DataFrame,
    events_df: pd.DataFrame,
    flags_df: pd.DataFrame,
    train_vp: pd.DataFrame,
    baselines: dict[str, object],
    pre_hashes: dict[Path, str],
    cfg: ConfidenceConfig,
) -> tuple[list[tuple[str, bool, str, str]], str]:
    """Run all 20 mandatory checks plus 6-event independent numerical audits."""
    checks: list[tuple[str, bool, str, str]] = []

    # 1. All 32 detected events processed
    c1 = len(diagnoses) == 32 and len(cf_df) == 32
    checks.append(("1. All 32 detected events processed", c1, "32 diagnoses & counterfactual rows", f"diag={len(diagnoses)}, cf={len(cf_df)}"))

    # 2. Exactly 1 diagnosis per event
    diag_ids = [d["event_id"] for d in diagnoses]
    c2 = len(diag_ids) == 32 and len(set(diag_ids)) == 32 and set(diag_ids) == set(events_df["event_id"])
    checks.append(("2. Every event has exactly one diagnosis", c2, "32 unique IDs matching injected_events.csv", f"unique={len(set(diag_ids))}"))

    # 3. 7 candidate causes retained per event
    c3 = all(len(d["candidate_causes"]) == 7 for d in diagnoses)
    checks.append(("3. Seven candidate causes retained per event", c3, "7 causes in every diagnosis", f"all_7={c3}"))

    # 4. Top-3 rankings match ranked_causes.csv
    c4 = True
    for d in diagnoses:
        r0 = ranked_df[(ranked_df["event_id"] == d["event_id"]) & (ranked_df["rank"] == 1)].iloc[0]
        if [d["top1_cause"], d["top2_cause"], d["top3_cause"]] != [r0["top1_cause"], r0["top2_cause"], r0["top3_cause"]]:
            c4 = False
    checks.append(("4. Top-three rankings match ranked_causes.csv", c4, "Exact top-3 parity across 32 events", f"matched={c4}"))

    # 5. Counterfactual restoration uses correct cause-specific baseline
    expected_methods = {
        "Soiling": "restore_median_clean_training_performance_ratio",
        "Partial_Shading": "restore_physics_based_expected_dc_power",
        "String_Module_Degradation": "restore_physics_based_expected_dc_power",
        "Inverter_Fault": "restore_median_clean_training_ac_dc_ratio",
        "Grid_Curtailment": "restore_median_clean_training_ac_dc_ratio",
        "Sensor_Fault": "restore_model_corrected_irradiance",
        "Environmental_Transient": "restore_clean_training_tod_median_irradiance",
    }
    c5 = all(row["baseline_method"] == expected_methods[row["top_ranked_cause"]] for _, row in cf_df.iterrows())
    checks.append(("5. Counterfactual uses correct cause-specific baseline", c5, "Exact method match for all 32 events", f"matched={c5}"))

    # 6. Clean training data alone determines baselines
    c6 = bool((train_vp["split"] == "train").all() and train_vp["is_valid_physics"].astype(bool).all() and baselines["n_train_valid_physics"] == 20556)
    checks.append(("6. Clean training data alone determines baselines", c6, "20556 valid-physics split=='train' rows", f"n={baselines['n_train_valid_physics']}, ok={c6}"))

    # 7. No ground-truth injection labels accessed
    script_text = Path(__file__).read_text(encoding="utf-8")
    read_csv_lines = [ln.strip() for ln in script_text.splitlines() if "read_csv(" in ln]
    reads_labels = any("label" in ln.lower() or "injected_test_data" in ln.lower() for ln in read_csv_lines)
    no_label_cols = len(FORBIDDEN_LABEL_COLUMNS.intersection(cf_df.columns)) == 0
    c7 = (not reads_labels) and no_label_cols
    checks.append(("7. No ground-truth injection labels accessed", c7, "0 label reads, 0 label cols", f"reads_labels={reads_labels}, no_label_cols={no_label_cols}"))

    # 8. Invalid denominators handled
    inv_denom = cf_df[cf_df["observed_power_loss"] <= cfg.denom_epsilon]
    c8 = bool((~inv_denom["counterfactual_available"]).all() and inv_denom["explained_fraction"].isna().all())
    checks.append(("8. Invalid denominators handled", c8, "All non-positive denominators marked NA/unavailable", f"nonpositive_denoms={len(inv_denom)}, safe={c8}"))

    # 9. Explained fractions within [0, 1] when valid
    ef_valid = cf_df.loc[cf_df["counterfactual_available"], "explained_fraction"]
    c9 = bool(ef_valid.notna().all() and np.isfinite(ef_valid).all() and ((ef_valid >= 0.0) & (ef_valid <= 1.0)).all())
    checks.append(("9. Explained fractions within [0, 1] when valid", c9, "All available values finite in [0,1]", f"n_valid={len(ef_valid)}, ok={c9}"))

    # 10. Exactly 20 stability runs recorded per event
    run_counts = stab_df.groupby("event_id")["run_id"].nunique()
    c10 = bool(len(stab_df) == 640 and (run_counts == 20).all())
    checks.append(("10. Exactly 20 stability runs recorded per event", c10, "640 rows (20 per event)", f"rows={len(stab_df)}, min={int(run_counts.min())}, max={int(run_counts.max())}"))

    # 11. Stability values within [0, 1]
    stabs = pd.Series([d["ranking_stability"] for d in diagnoses], dtype=float)
    c11 = bool(np.isfinite(stabs).all() and ((stabs >= 0.0) & (stabs <= 1.0)).all())
    checks.append(("11. Stability values within [0, 1]", c11, "All 32 values finite in [0,1]", f"min={stabs.min():.2f}, max={stabs.max():.2f}"))

    # 12. Conformal Q90 uses clean training residuals only
    indep_q90 = float(train_vp["residual_pct"].dropna().abs().quantile(0.90, interpolation="linear"))
    c12 = abs(indep_q90 - float(baselines["q90_abs_res_pct"])) < 1e-12
    checks.append(("12. Conformal Q90 uses clean training residuals only", c12, f"Q90={indep_q90:.6f}%", f"computed={baselines['q90_abs_res_pct']:.6f}%, match={c12}"))

    # 13. Ranking margins independently reproducible
    c13 = True
    for d in diagnoses:
        r0 = ranked_df[(ranked_df["event_id"] == d["event_id"]) & (ranked_df["rank"] == 1)].iloc[0]
        t1, t2 = float(r0["top1_final_score"]), float(r0["top2_final_score"])
        indep_m = _clamp01((t1 - t2) / max(abs(t1), cfg.margin_epsilon)) if t1 != t2 else 0.0
        if abs(indep_m - float(d["normalized_ranking_margin"])) > 1e-12:
            c13 = False
    checks.append(("13. Ranking margins independently reproducible", c13, "Exact match across 32 events", f"reproducible={c13}"))

    # 14. Confidence calculations independently reproducible
    c14 = True
    for d in diagnoses:
        if d["explained_fraction"] is None:
            if d["confidence_score"] is not None:
                c14 = False
        else:
            indep_c = (
                cfg.weight_stability * float(d["ranking_stability"])
                + cfg.weight_explained * float(d["explained_fraction"])
                + cfg.weight_margin * float(d["normalized_ranking_margin"])
            )
            if abs(indep_c - float(d["confidence_score"])) > 1e-12:
                c14 = False
    checks.append(("14. Confidence calculations independently reproducible", c14, "Exact match when available; NA when counterfactual NA", f"reproducible={c14}"))

    # 15 & 16. HIGH/MEDIUM/UNKNOWN rules correctly applied & UNKNOWN cases preserved
    c15, c16 = True, True
    n_unknown = 0
    for d in diagnoses:
        cs = d["confidence_score"]
        ef = d["explained_fraction"]
        st = d["final_status"]
        if cs is None or ef is None or ef < 0.30 or cs < 0.40:
            n_unknown += 1
            if st != "UNKNOWN / NEEDS INVESTIGATION":
                c15 = False
                c16 = False
        elif cs >= 0.60:
            if st != "HIGH":
                c15 = False
        else:
            if st != "MEDIUM":
                c15 = False
    checks.append(("15. HIGH/MEDIUM/UNKNOWN rules correctly applied", c15, "Exact threshold enforcement", f"exact={c15}"))
    checks.append(("16. UNKNOWN cases preserved", c16, "All low/missing/unexplained cases set to UNKNOWN", f"unknown_count={n_unknown}, preserved={c16}"))

    # 17. Maintenance recommendations match top-ranked cause or UNKNOWN status
    c17 = True
    for d in diagnoses:
        exp_rec = (
            MAINTENANCE_RECOMMENDATIONS["UNKNOWN"]
            if d["final_status"] == "UNKNOWN / NEEDS INVESTIGATION"
            else MAINTENANCE_RECOMMENDATIONS[d["top1_cause"]]
        )
        if d["recommended_action"] != exp_rec:
            c17 = False
    checks.append(("17. Maintenance recommendations match cause or UNKNOWN", c17, "Exact recommendation mapping for 32 events", f"matched={c17}"))

    # 18. No unverified kWh claims produced
    json_str = cfg.out_diagnoses_path.read_text(encoding="utf-8")
    c18 = all(d["energy_loss"]["units_verified"] is False for d in diagnoses) and ("\"verified_kwh\"" not in json_str)
    checks.append(("18. No unverified kWh claims produced", c18, "units_verified=False & explicit raw impact unit label", f"unverified_flagged={c18}"))

    # 19. JSON parses successfully
    parsed_json = json.loads(json_str)
    c19 = isinstance(parsed_json, dict) and len(parsed_json.get("diagnoses", [])) == 32
    checks.append(("19. JSON parses successfully", c19, "Valid JSON with 32 diagnosis records", f"parsed_ok={c19}"))

    # 20. All original Phase 1 and Phase 2 outputs remain unchanged
    post_hashes = {p: sha256_file(p) for p in pre_hashes}
    c20 = all(pre_hashes[p] == post_hashes[p] for p in pre_hashes)
    checks.append(("20. Original Phase 1 & Phase 2 outputs unchanged", c20, f"All {len(pre_hashes)} SHA-256 hashes unchanged", f"verified={len(pre_hashes)}, matched={c20}"))

    # Independent manual audit of 6 diverse events:
    # - Inverter fault (AC/DC derating): EVT_0008
    # - Grid curtailment: EVT_0013
    # - Partial shading: EVT_0002
    # - Sensor fault (unavailable counterfactual, non-positive loss): EVT_0009
    # - Low-confidence / UNKNOWN inverter trip (low explained fraction): EVT_0027
    # - Unavailable counterfactual (zero DC throughout): EVT_0030
    audit_ids = ["EVT_0008", "EVT_0013", "EVT_0002", "EVT_0009", "EVT_0027", "EVT_0030"]
    audit_lines: list[str] = []

    for eid in audit_ids:
        d = next(x for x in diagnoses if x["event_id"] == eid)
        obs = flags_df[
            (flags_df["inverter_id"] == d["inverter_id"])
            & (flags_df["timestamp"] >= pd.Timestamp(d["time_window"]["start_time"]))
            & (flags_df["timestamp"] <= pd.Timestamp(d["time_window"]["end_time"]))
        ].sort_values("timestamp")
        mean_abs_res = float(obs["residual_pct_injected"].abs().mean())
        t1, t2 = float(d["top1_score"]), float(d["top2_score"])
        m_margin = _clamp01((t1 - t2) / max(abs(t1), cfg.margin_epsilon)) if t1 != t2 else 0.0
        m_stab = float(stab_df[stab_df["event_id"] == eid]["retained_top1"].mean())
        cf_r = cf_df[cf_df["event_id"] == eid].iloc[0]

        cf_pow_str = "NA" if pd.isna(cf_r["counterfactual_power"]) else f"{cf_r['counterfactual_power']:.4f}"
        ef_str = "NA" if pd.isna(cf_r["explained_fraction"]) else f"{cf_r['explained_fraction']:.6f}"
        audit_lines.extend([
            "",
            f"--- Manual Audit {eid} | top1={d['top1_cause']} | status={d['final_status']} ---",
            f"  Window:              {d['time_window']['start_time']} -> {d['time_window']['end_time']} ({d['time_window']['duration_minutes']}m)",
            f"  Counterfactual:      method={cf_r['baseline_method']}, status={cf_r['counterfactual_validation_status']}",
            f"  Power values:        P_act={cf_r['actual_power']:.4f}, P_exp={cf_r['expected_power']:.4f}, "
            f"P_cf={cf_pow_str}, loss={cf_r['observed_power_loss']:.4f}",
            f"  Explained fraction:  {ef_str} (diagnosis={d['explained_fraction']})",
            f"  Stability (20 runs): {int(stab_df[stab_df['event_id'] == eid]['retained_top1'].sum())}/20 = {m_stab:.4f} "
            f"(diagnosis={d['ranking_stability']:.4f})",
            f"  Margin:              ({t1:.6f} - {t2:.6f}) / {max(abs(t1), cfg.margin_epsilon):.6f} = {m_margin:.6f} "
            f"(diagnosis={d['normalized_ranking_margin']:.6f})",
            f"  Conformal check:     mean|res%|={mean_abs_res:.4f}% vs Q90={baselines['q90_abs_res_pct']:.4f}% -> "
            f"abnormal={mean_abs_res > float(baselines['q90_abs_res_pct'])} (diagnosis={d['conformal_abnormality']['is_clearly_abnormal']})",
            f"  Confidence & action: conf={d['confidence_score']} -> status={d['final_status']} | action='{d['recommended_action']}'",
        ])

    lines = [
        "=" * 94,
        "PV-RCA PHASE 2 STEP 5 - FINAL VALIDATION REPORT",
        "=" * 94,
        f"Diagnoses JSON:      {cfg.out_diagnoses_path}",
        f"Counterfactual CSV:  {cfg.out_counterfactual_path}",
        f"Stability CSV:       {cfg.out_stability_path}",
        "",
        "1. MANDATORY VERIFICATION CHECKS",
    ]
    for name, ok, exp, act in checks:
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        lines.append(f"         Expected: {exp}")
        lines.append(f"         Actual:   {act}")

    lines.extend(["", "2. INDEPENDENT MANUAL AUDIT (6 DIVERSE EVENTS)", *audit_lines, "=" * 94])
    return checks, "\n".join(lines) + "\n"


def run_confidence_pipeline(cfg: ConfidenceConfig | None = None) -> list[dict[str, object]]:
    """Execute Phase 2 Step 5 counterfactual validation, stability, conformal, and diagnosis."""
    config = cfg or ConfidenceConfig()

    immutable_paths = [
        config.clean_features_path,
        config.clean_flags_path,
        config.clean_events_path,
        config.injected_data_path,
        config.labels_path,
        config.injected_flags_path,
        config.injected_events_path,
        config.fingerprints_path,
        config.ranked_causes_path,
        config.knowledge_graph_path,
        config.rootcause_validation_path,
    ]
    for p in immutable_paths:
        if not p.exists():
            raise FileNotFoundError(f"Required prior file missing: {p}")
    pre_hashes = {p: sha256_file(p) for p in immutable_paths}

    fp_mod = load_module(config.src_dir / "04_fingerprint.py", "pv_rca_fp")
    rc_mod = load_module(config.src_dir / "05_rootcause.py", "pv_rca_rc")
    fp_cfg = fp_mod.FingerprintConfig(project_root=config.project_root)
    rc_cfg = rc_mod.RootCauseConfig(project_root=config.project_root)

    train_vp = fp_mod.load_clean_training_data(config.clean_features_path)
    assert_no_label_columns(train_vp, config.clean_features_path.name)
    baselines = compute_clean_training_baselines(train_vp, config)
    tod_baselines, global_baselines = fp_mod.build_training_baselines(train_vp, fp_cfg.min_tod_samples)

    flags_df = pd.read_csv(config.injected_flags_path, parse_dates=["timestamp"])
    assert_no_label_columns(flags_df, config.injected_flags_path.name)
    flags_df["ac_dc_ratio_injected"] = np.where(
        flags_df["dc_power_injected"] > 0.0,
        flags_df["ac_power_injected"] / flags_df["dc_power_injected"],
        np.nan,
    )
    flags_df["tod"] = flags_df["timestamp"].dt.strftime("%H:%M")
    flags_df = flags_df.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True)

    events_df = pd.read_csv(config.injected_events_path, parse_dates=["start_time", "end_time"])
    fp_df = pd.read_csv(config.fingerprints_path, parse_dates=["start_time", "end_time", "event_midpoint_time"])
    ranked_df = pd.read_csv(config.ranked_causes_path, parse_dates=["start_time", "end_time"])
    for nm, dframe in [("injected_events", events_df), ("fingerprints", fp_df), ("ranked_causes", ranked_df)]:
        assert_no_label_columns(dframe, nm)

    rng = np.random.default_rng(config.random_seed)
    cf_rows: list[dict[str, object]] = []
    stab_rows: list[dict[str, object]] = []
    diagnoses: list[dict[str, object]] = []

    for _, fp_row in fp_df.sort_values("event_id").iterrows():
        eid = str(fp_row["event_id"])
        inv_id = str(fp_row["inverter_id"])
        st = pd.Timestamp(fp_row["start_time"])
        et = pd.Timestamp(fp_row["end_time"])

        ev_orig = events_df[events_df["event_id"] == eid].iloc[0]
        ev_ranks = ranked_df[ranked_df["event_id"] == eid].sort_values("rank")
        top1_row = ev_ranks.iloc[0]
        top1_cause = str(top1_row["top1_cause"])
        top1_score = float(top1_row["top1_final_score"])
        top2_score = float(top1_row["top2_final_score"])

        obs = flags_df[
            (flags_df["inverter_id"] == inv_id)
            & (flags_df["timestamp"] >= st)
            & (flags_df["timestamp"] <= et)
        ].sort_values("timestamp")

        # Part A: Counterfactual
        cf_res = evaluate_counterfactual(eid, top1_cause, obs, baselines, config)
        cf_rows.append(cf_res)

        # Part B: 20-run Stability
        stability, ev_stab_rows = run_stability_experiments(
            fp_row=fp_row,
            orig_top1=top1_cause,
            flags_df=flags_df,
            tod_baselines=tod_baselines,
            global_baselines=global_baselines,
            fp_mod=fp_mod,
            rc_mod=rc_mod,
            fp_cfg=fp_cfg,
            rc_cfg=rc_cfg,
            rng=rng,
            cfg=config,
        )
        stab_rows.extend(ev_stab_rows)

        # Part C: Conformal abnormality check
        mean_abs_res_pct = float(obs["residual_pct_injected"].abs().mean())
        q90_thresh = float(baselines["q90_abs_res_pct"])
        is_abn = bool(mean_abs_res_pct > q90_thresh)

        # Part D: Normalized ranking margin
        norm_margin = (
            _clamp01((top1_score - top2_score) / max(abs(top1_score), config.margin_epsilon))
            if top1_score != top2_score
            else 0.0
        )

        # Part E & F: Confidence & Final Decision Status
        cf_avail = bool(cf_res["counterfactual_available"])
        ef_val = cf_res["explained_fraction"]
        if (not cf_avail) or pd.isna(ef_val):
            conf_score: float | None = None
            ef_json: float | None = None
            comp_avail = {
                "stability": True,
                "explained_fraction": False,
                "ranking_margin": True,
                "missing_components": ["explained_fraction"],
            }
            final_status = "UNKNOWN / NEEDS INVESTIGATION"
        else:
            ef_float = float(ef_val)
            ef_json = ef_float
            conf_score = (
                config.weight_stability * stability
                + config.weight_explained * ef_float
                + config.weight_margin * norm_margin
            )
            comp_avail = {
                "stability": True,
                "explained_fraction": True,
                "ranking_margin": True,
                "missing_components": [],
            }
            if conf_score < config.medium_conf_threshold or ef_float < config.min_explained_threshold:
                final_status = "UNKNOWN / NEEDS INVESTIGATION"
            elif conf_score >= config.high_conf_threshold:
                final_status = "HIGH"
            else:
                final_status = "MEDIUM"

        # Part G: Maintenance recommendation & unit-safe priority
        rec_action = (
            MAINTENANCE_RECOMMENDATIONS["UNKNOWN"]
            if final_status == "UNKNOWN / NEEDS INVESTIGATION"
            else MAINTENANCE_RECOMMENDATIONS[top1_cause]
        )
        raw_dc_energy_loss = float(ev_orig["total_energy_loss_kwh"])
        duration_hr = float(fp_row["duration_minutes"]) / 60.0
        raw_cf_energy_loss = max(float(cf_res["observed_power_loss"]), 0.0) * duration_hr
        priority_val: float | None = (
            float(raw_cf_energy_loss * conf_score) if conf_score is not None else None
        )

        diagnoses.append(
            {
                "event_id": eid,
                "inverter_id": inv_id,
                "time_window": {
                    "start_time": st.isoformat(),
                    "end_time": et.isoformat(),
                    "duration_minutes": float(fp_row["duration_minutes"]),
                    "time_of_day": str(fp_row["time_of_day"]),
                    "event_shape": str(fp_row["event_shape"]),
                },
                "detected_deviations": {
                    "dc_power_pct_dev": float(fp_row["dc_power_pct_dev"]),
                    "dc_power_direction": str(fp_row["dc_power_direction"]),
                    "ac_power_pct_dev": float(fp_row["ac_power_pct_dev"]),
                    "ac_power_direction": str(fp_row["ac_power_direction"]),
                    "performance_ratio_pct_dev": float(fp_row["performance_ratio_pct_dev"]),
                    "performance_ratio_direction": str(fp_row["performance_ratio_direction"]),
                    "ac_dc_ratio_pct_dev": (
                        None if pd.isna(fp_row["ac_dc_ratio_pct_dev"]) else float(fp_row["ac_dc_ratio_pct_dev"])
                    ),
                    "ac_dc_ratio_direction": (
                        "NA" if pd.isna(fp_row["ac_dc_ratio_direction"]) else str(fp_row["ac_dc_ratio_direction"])
                    ),
                    "irradiance_pct_dev": float(fp_row["irradiance_pct_dev"]),
                    "irradiance_direction": str(fp_row["irradiance_direction"]),
                    "module_temp_pct_dev": float(fp_row["module_temp_pct_dev"]),
                    "module_temp_direction": str(fp_row["module_temp_direction"]),
                    "residual_pct_mean": float(fp_row["irr_power_consistency_mean"]),
                    "signal_deviation_order": (
                        None if pd.isna(fp_row["signal_deviation_order"]) else str(fp_row["signal_deviation_order"])
                    ),
                },
                "energy_loss": {
                    "raw_event_dc_loss_impact": raw_dc_energy_loss,
                    "raw_counterfactual_loss_impact": raw_cf_energy_loss,
                    "units_verified": False,
                    "unit_status": "UNVERIFIED_POWER_HOUR (raw CSV headers do not verify W vs kW)",
                },
                "candidate_causes": [
                    {
                        "rank": int(r["rank"]),
                        "cause": str(r["cause"]),
                        "signature_score": float(r["signature_score"]),
                        "granger_evidence": None if pd.isna(r["granger_evidence"]) else float(r["granger_evidence"]),
                        "granger_available": bool(r["granger_available"]),
                        "final_score": float(r["final_score"]),
                        "supporting_physical_evidence": str(r["supporting_physical_evidence"]),
                    }
                    for _, r in ev_ranks.iterrows()
                ],
                "top1_cause": top1_cause,
                "top2_cause": str(top1_row["top2_cause"]),
                "top3_cause": str(top1_row["top3_cause"]),
                "top1_score": top1_score,
                "top2_score": top2_score,
                "top3_score": float(top1_row["top3_final_score"]),
                "counterfactual_baseline": {
                    "method": cf_res["baseline_method"],
                    "baseline_value": float(cf_res["baseline_value"]),
                },
                "actual_power": float(cf_res["actual_power"]),
                "expected_power": float(cf_res["expected_power"]),
                "counterfactual_power": (
                    None if pd.isna(cf_res["counterfactual_power"]) else float(cf_res["counterfactual_power"])
                ),
                "explained_fraction": ef_json,
                "counterfactual_available": cf_avail,
                "counterfactual_validation_status": str(cf_res["counterfactual_validation_status"]),
                "counterfactual_limitations": str(cf_res["limitations"]),
                "ranking_stability": stability,
                "stability_experiments_summary": {
                    "n_runs": config.n_stability_runs,
                    "n_retained_top1": int(sum(1 for x in ev_stab_rows if x["retained_top1"])),
                    "outcomes": [
                        {
                            "run_id": int(x["run_id"]),
                            "window_shift_minutes": int(x["window_shift_minutes"]),
                            "perturbed_top1_cause": str(x["perturbed_top1_cause"]),
                            "retained_top1": bool(x["retained_top1"]),
                        }
                        for x in ev_stab_rows
                    ],
                    "audit_file": str(config.out_stability_path),
                },
                "conformal_abnormality": {
                    "q90_threshold_abs_residual_pct": q90_thresh,
                    "quantile_method": config.conformal_quantile_method,
                    "event_mean_abs_residual_pct": mean_abs_res_pct,
                    "is_clearly_abnormal": is_abn,
                },
                "normalized_ranking_margin": norm_margin,
                "confidence_score": conf_score,
                "confidence_components": comp_avail,
                "confidence_weights_design_choice": {
                    "stability": config.weight_stability,
                    "explained_fraction": config.weight_explained,
                    "ranking_margin": config.weight_margin,
                },
                "final_status": final_status,
                "supporting_evidence": str(top1_row["supporting_physical_evidence"]),
                "recommended_action": rec_action,
                "top1_cause_specific_recommendation": MAINTENANCE_RECOMMENDATIONS[top1_cause],
                "priority_raw_impact_x_confidence": priority_val,
                "priority_units_verified": False,
            }
        )

    cf_df = pd.DataFrame(cf_rows)
    stab_df = pd.DataFrame(stab_rows)

    config.out_diagnoses_path.parent.mkdir(parents=True, exist_ok=True)
    cf_df.to_csv(config.out_counterfactual_path, index=False)
    stab_df.to_csv(config.out_stability_path, index=False)

    payload = {
        "metadata": {
            "stage": "Phase 2 Step 5 - Counterfactual Validation, Confidence Estimation & Final Diagnosis",
            "n_events": len(diagnoses),
            "clean_training_rows_used": baselines["n_train_valid_physics"],
            "conformal_q90_abs_residual_pct": baselines["q90_abs_res_pct"],
            "conformal_quantile_method": config.conformal_quantile_method,
            "confidence_weights": {
                "stability": config.weight_stability,
                "explained_fraction": config.weight_explained,
                "normalized_ranking_margin": config.weight_margin,
            },
            "units_verified": False,
        },
        "diagnoses": diagnoses,
    }
    config.out_diagnoses_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summary_text = build_confidence_summary(diagnoses, cf_df, stab_df, baselines, config)
    config.out_summary_path.write_text(summary_text, encoding="utf-8")

    checks, val_text = run_validation_and_audits(
        diagnoses=diagnoses,
        cf_df=cf_df,
        stab_df=stab_df,
        fp_df=fp_df,
        ranked_df=ranked_df,
        events_df=events_df,
        flags_df=flags_df,
        train_vp=train_vp,
        baselines=baselines,
        pre_hashes=pre_hashes,
        cfg=config,
    )
    config.out_validation_path.write_text(val_text, encoding="utf-8")

    print(summary_text)
    print(val_text)

    failed = [name for name, ok, _, _ in checks if not ok]
    if failed:
        raise RuntimeError(f"Phase 2 Step 5 validation failed for: {failed}")
    return diagnoses


if __name__ == "__main__":
    try:
        run_confidence_pipeline()
    except Exception as exc:
        print(f"[ERROR] Confidence estimation failed: {exc}", file=sys.stderr)
        sys.exit(1)
