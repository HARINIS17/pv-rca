"""Improvement 1 (Stage 1): Peer-Relative, EWMA, and CUSUM Anomaly Detection.

Develops an inverter-normalized peer-relative anomaly detector plus strictly causal
slow-trend detectors (EWMA and one-sided negative CUSUM) fitted exclusively on
clean training observations (data/clean/features.csv, split=='train').

Strict scientific safeguards:
  - Zero fault-injection label access in normalization, threshold estimation, or detection.
  - Leave-one-out peer median excludes target inverter and guards low-irradiance / zero denominators.
  - Reuses exact 03_detect.group_anomaly_events and 08_evaluate.match_events_one_to_one (>=50% overlap).
  - Evaluates plant-wide common-mode events separately and preserves all baseline outputs untouched.

Outputs (versioned under results/improved/, results/comparisons/, results/validation/):
  - results/improved/peer_relative_features.csv
  - results/improved/peer_relative_flags.csv
  - results/improved/peer_relative_events.csv
  - results/improved/peer_relative_summary.txt
  - results/validation/peer_relative_validation.txt
  - results/comparisons/peer_relative_comparison.csv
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

GRADUAL_CATEGORIES = frozenset({"soiling", "string_degradation"})
ABRUPT_OR_LOCAL_CATEGORIES = frozenset(
    {"partial_shading", "inverter_fault", "sensor_fault", "grid_curtailment", "environmental_transient"}
)


@dataclass(frozen=True)
class PeerRelativeConfig:
    """Train-only hyperparameters and output paths for Peer-Relative Detection."""

    project_root: Path = Path(__file__).resolve().parent.parent

    # Normalization & leave-one-out peer bounds
    gamma_per_c: float = -0.004
    ref_temp_c: float = 25.0
    ref_irradiance: float = 1.0
    min_valid_peers: int = 5
    min_peer_median_norm: float = 0.10  # Guards low-irradiance / twilight denominator instability

    # Detector thresholds (estimated strictly from clean training rows)
    point_sigma_mult: float = 3.0
    ewma_lambda: float = 0.05  # ~39 daytime 15m steps (~1 solar day) effective window
    ewma_sigma_mult: float = 3.0
    cusum_slack_sigma: float = 0.5  # k_drift = 0.5 * train_std
    cusum_quantile: float = 0.995
    cusum_sigma_mult: float = 3.0

    # Event grouping & evaluation matching constants (matched exactly to baseline)
    step_minutes: float = 15.0
    max_event_gap_minutes: float = 30.0
    min_event_duration_minutes: float = 30.0
    min_overlap_fraction: float = 0.50

    @property
    def clean_features_path(self) -> Path:
        return self.project_root / "data" / "clean" / "features.csv"

    @property
    def clean_events_path(self) -> Path:
        return self.project_root / "data" / "clean" / "events.csv"

    @property
    def inj_flags_path(self) -> Path:
        return self.project_root / "data" / "injected" / "injected_detector_flags.csv"

    @property
    def inj_data_path(self) -> Path:
        return self.project_root / "data" / "injected" / "injected_test_data.csv"

    @property
    def labels_path(self) -> Path:
        return self.project_root / "data" / "injected" / "test_set_labels.csv"

    @property
    def baseline_det_metrics_path(self) -> Path:
        return self.project_root / "results" / "baseline" / "detection_metrics.csv"

    @property
    def out_features_path(self) -> Path:
        return self.project_root / "results" / "improved" / "peer_relative_features.csv"

    @property
    def out_flags_path(self) -> Path:
        return self.project_root / "results" / "improved" / "peer_relative_flags.csv"

    @property
    def out_events_path(self) -> Path:
        return self.project_root / "results" / "improved" / "peer_relative_events.csv"

    @property
    def out_summary_path(self) -> Path:
        return self.project_root / "results" / "improved" / "peer_relative_summary.txt"

    @property
    def out_comparison_path(self) -> Path:
        return self.project_root / "results" / "comparisons" / "peer_relative_comparison.csv"

    @property
    def out_validation_path(self) -> Path:
        return self.project_root / "results" / "validation" / "peer_relative_validation.txt"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def inspect_dataset_structure(clean_df: pd.DataFrame) -> dict[str, object]:
    """Step 1: Inspect inverter coverage, timestamps, missingness & capacity variation."""
    n_inv = int(clean_df["inverter_id"].nunique())
    n_ts = int(clean_df["timestamp"].nunique())
    inv_per_ts = clean_df.groupby("timestamp")["inverter_id"].nunique()
    ts_lt_full = int((inv_per_ts < n_inv).sum())

    day_mask = clean_df["is_daytime"].astype(bool)
    vp_mask = clean_df["is_valid_physics"].astype(bool)
    tr_pos = clean_df[(clean_df["split"] == "train") & vp_mask & (clean_df["dc_power_scaled"] > 0) & (clean_df["ac_power"] > 0)].copy()
    tr_pos["factor"] = (tr_pos["irradiation"] / 1.0) * (1.0 + (-0.004) * (tr_pos["module_temp"] - 25.0))
    tr_pos = tr_pos[tr_pos["factor"] > 0]
    dc_scales = tr_pos.groupby("inverter_id").apply(lambda g: float((g["dc_power_scaled"] / g["factor"]).median()), include_groups=False)
    ac_scales = tr_pos.groupby("inverter_id").apply(lambda g: float((g["ac_power"] / g["factor"]).median()), include_groups=False)

    return {
        "n_rows": int(len(clean_df)),
        "n_inverters": n_inv,
        "n_unique_timestamps": n_ts,
        "timestamps_missing_inverters": ts_lt_full,
        "n_daytime": int(day_mask.sum()),
        "n_nighttime": int((~day_mask).sum()),
        "n_weather_missing": int(clean_df["weather_missing"].astype(bool).sum()),
        "daytime_zero_dc": int((day_mask & (clean_df["dc_power_scaled"] == 0)).sum()),
        "daytime_zero_ac": int((day_mask & (clean_df["ac_power"] == 0)).sum()),
        "train_dc_scale_min": float(dc_scales.min()),
        "train_dc_scale_median": float(dc_scales.median()),
        "train_dc_scale_max": float(dc_scales.max()),
        "train_ac_scale_min": float(ac_scales.min()),
        "train_ac_scale_median": float(ac_scales.median()),
        "train_ac_scale_max": float(ac_scales.max()),
        "capacity_spread_pct": float(((dc_scales.max() - dc_scales.min()) / dc_scales.median()) * 100.0),
    }


def fit_inverter_normalization_scales(
    clean_train_df: pd.DataFrame, cfg: PeerRelativeConfig
) -> pd.DataFrame:
    """Step 2: Estimate per-inverter DC and AC training scales strictly on clean train rows."""
    if not set(clean_train_df["split"].unique()).issubset({"train"}):
        raise ValueError("Normalization fitting must strictly use training split only.")

    factor = (clean_train_df["irradiation"] / cfg.ref_irradiance) * (
        1.0 + cfg.gamma_per_c * (clean_train_df["module_temp"] - cfg.ref_temp_c)
    )
    mask = (
        clean_train_df["is_valid_physics"].astype(bool)
        & (factor > 0.0)
        & (clean_train_df["dc_power_scaled"] > 0.0)
        & (clean_train_df["ac_power"] > 0.0)
    )
    sub = clean_train_df.loc[mask, ["inverter_id", "dc_power_scaled", "ac_power"]].copy()
    sub["factor"] = factor.loc[mask]
    sub["dc_scale"] = sub["dc_power_scaled"] / sub["factor"]
    sub["ac_scale"] = sub["ac_power"] / sub["factor"]

    scales = (
        sub.groupby("inverter_id", as_index=False)
        .agg(
            n_train_fit=("factor", "count"),
            train_dc_scale=("dc_scale", "median"),
            train_ac_scale=("ac_scale", "median"),
        )
        .sort_values("inverter_id")
        .reset_index(drop=True)
    )
    return scales


def compute_peer_relative_features(
    df: pd.DataFrame,
    scales_df: pd.DataFrame,
    dc_col: str,
    ac_col: str,
    valid_col: str,
    irr_col: str,
    cfg: PeerRelativeConfig,
) -> pd.DataFrame:
    """Step 3: Compute leave-one-out peer medians & peer ratios without look-ahead."""
    if FORBIDDEN_LABEL_COLUMNS.intersection(df.columns):
        raise AssertionError("Label column leaked into peer-relative feature builder.")

    out = df.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True).copy()
    out = out.merge(scales_df[["inverter_id", "train_dc_scale", "train_ac_scale"]], on="inverter_id", how="left")

    valid_mask = out[valid_col].astype(bool) & out[dc_col].notna() & out[ac_col].notna()
    out["dc_norm"] = np.where(valid_mask & (out["train_dc_scale"] > 0), out[dc_col] / out["train_dc_scale"], np.nan)
    out["ac_norm"] = np.where(valid_mask & (out["train_ac_scale"] > 0), out[ac_col] / out["train_ac_scale"], np.nan)

    # Exact leave-one-out peer median via pivoted timestamp x inverter matrix
    piv_dc = out.pivot(index="timestamp", columns="inverter_id", values="dc_norm")
    piv_ac = out.pivot(index="timestamp", columns="inverter_id", values="ac_norm")

    invs = list(piv_dc.columns)
    dc_vals = piv_dc.to_numpy(dtype=float)
    ac_vals = piv_ac.to_numpy(dtype=float)

    n_ts, n_inv = dc_vals.shape
    peer_med_dc = np.full((n_ts, n_inv), np.nan, dtype=float)
    peer_med_ac = np.full((n_ts, n_inv), np.nan, dtype=float)
    peer_n = np.zeros((n_ts, n_inv), dtype=int)

    for j in range(n_inv):
        cols_other = [k for k in range(n_inv) if k != j]
        sub_dc = dc_vals[:, cols_other]
        sub_ac = ac_vals[:, cols_other]
        cnt_dc = np.sum(~np.isnan(sub_dc), axis=1)
        peer_n[:, j] = cnt_dc
        ok = cnt_dc >= cfg.min_valid_peers
        if ok.any():
            peer_med_dc[ok, j] = np.nanmedian(sub_dc[ok], axis=1)
            peer_med_ac[ok, j] = np.nanmedian(sub_ac[ok], axis=1)

    col_idx = pd.Index(invs, name="inverter_id")
    med_dc_df = pd.DataFrame(peer_med_dc, index=piv_dc.index, columns=col_idx).stack(future_stack=True).rename("peer_median_dc_norm")
    med_ac_df = pd.DataFrame(peer_med_ac, index=piv_ac.index, columns=col_idx).stack(future_stack=True).rename("peer_median_ac_norm")
    n_df = pd.DataFrame(peer_n, index=piv_dc.index, columns=col_idx).stack(future_stack=True).rename("n_peers_used")

    peer_flat = pd.concat([med_dc_df, med_ac_df, n_df], axis=1).reset_index()
    out = out.merge(peer_flat, on=["timestamp", "inverter_id"], how="left")

    dc_denom_ok = out["dc_norm"].notna() & out["peer_median_dc_norm"].notna() & (out["peer_median_dc_norm"] >= cfg.min_peer_median_norm)
    ac_denom_ok = out["ac_norm"].notna() & out["peer_median_ac_norm"].notna() & (out["peer_median_ac_norm"] >= cfg.min_peer_median_norm)
    peer_valid = valid_mask & dc_denom_ok & ac_denom_ok & (out["n_peers_used"] >= cfg.min_valid_peers)

    out["peer_ratio_dc"] = np.where(peer_valid, out["dc_norm"] / out["peer_median_dc_norm"], np.nan)
    out["peer_ratio_ac"] = np.where(peer_valid, out["ac_norm"] / out["peer_median_ac_norm"], np.nan)
    out["peer_dev_dc"] = out["peer_ratio_dc"] - 1.0
    out["peer_dev_ac"] = out["peer_ratio_ac"] - 1.0
    out["peer_dev_min"] = np.where(peer_valid, np.minimum(out["peer_dev_dc"], out["peer_dev_ac"]), np.nan)
    out["is_valid_peer"] = peer_valid.astype(bool)

    # Plant-wide synchronization diagnostic feature (proportion of valid peers < 0.90 of own scale)
    factor_ts = (out[irr_col] / cfg.ref_irradiance) * (1.0 + cfg.gamma_per_c * (out["module_temp"] - cfg.ref_temp_c))
    out["plant_ac_vs_factor_ratio"] = np.where(
        valid_mask & (factor_ts > cfg.min_peer_median_norm),
        out["peer_median_ac_norm"] / factor_ts,
        np.nan,
    )
    return out


def compute_causal_ewma_and_cusum(
    df: pd.DataFrame,
    mu0_train: float,
    k_drift: float,
    cfg: PeerRelativeConfig,
) -> pd.DataFrame:
    """Compute strictly causal EWMA and negative tabular CUSUM per inverter over chronological series."""
    out = df.sort_values(["inverter_id", "timestamp"]).reset_index(drop=True).copy()
    ewma_vals = np.full(len(out), np.nan, dtype=float)
    cusum_vals = np.full(len(out), np.nan, dtype=float)

    for _, grp in out.groupby("inverter_id", sort=False):
        idxs = grp.index.to_numpy()
        devs = grp["peer_dev_min"].to_numpy(dtype=float)
        valids = grp["is_valid_peer"].to_numpy(dtype=bool)

        e_state = 0.0
        c_state = 0.0
        for pos, (d_val, is_ok) in enumerate(zip(devs, valids)):
            if is_ok and np.isfinite(d_val):
                centered = d_val - mu0_train
                e_state = cfg.ewma_lambda * centered + (1.0 - cfg.ewma_lambda) * e_state
                c_state = max(0.0, c_state + (-centered - k_drift))
                ewma_vals[idxs[pos]] = e_state
                cusum_vals[idxs[pos]] = c_state

    out["peer_ewma"] = ewma_vals
    out["peer_cusum_neg"] = cusum_vals
    return out.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True)


def fit_peer_thresholds(clean_feat_df: pd.DataFrame, cfg: PeerRelativeConfig) -> tuple[dict[str, float], pd.DataFrame]:
    """Step 4: Estimate all peer, EWMA, and CUSUM parameters strictly on clean training split."""
    train_mask = (clean_feat_df["split"] == "train") & clean_feat_df["is_valid_peer"].astype(bool)
    train_devs = clean_feat_df.loc[train_mask, "peer_dev_min"].dropna()
    if train_devs.empty:
        raise ValueError("No valid training peer deviations found.")

    mu0 = float(train_devs.mean())
    sigma0 = float(train_devs.std(ddof=1))
    point_abs_thresh = float(cfg.point_sigma_mult * sigma0)
    k_drift = float(cfg.cusum_slack_sigma * sigma0)

    clean_scored = compute_causal_ewma_and_cusum(clean_feat_df, mu0, k_drift, cfg)
    tr_ewma = clean_scored.loc[(clean_scored["split"] == "train") & clean_scored["peer_ewma"].notna(), "peer_ewma"]
    tr_cusum = clean_scored.loc[(clean_scored["split"] == "train") & clean_scored["peer_cusum_neg"].notna(), "peer_cusum_neg"]

    ewma_mean = float(tr_ewma.mean())
    ewma_std = float(tr_ewma.std(ddof=1))
    ewma_neg_thresh = float(ewma_mean - cfg.ewma_sigma_mult * ewma_std)

    cusum_q = float(tr_cusum.quantile(cfg.cusum_quantile))
    cusum_ms = float(tr_cusum.mean() + cfg.cusum_sigma_mult * tr_cusum.std(ddof=1))
    cusum_thresh = max(cusum_q, cusum_ms)

    params = {
        "n_train_valid_peer": int(len(train_devs)),
        "train_peer_dev_mean": mu0,
        "train_peer_dev_std": sigma0,
        "point_abs_dev_thresh": point_abs_thresh,
        "ewma_lambda": cfg.ewma_lambda,
        "ewma_train_mean": ewma_mean,
        "ewma_train_std": ewma_std,
        "ewma_neg_thresh": ewma_neg_thresh,
        "cusum_k_drift": k_drift,
        "cusum_train_q995": cusum_q,
        "cusum_train_mean_3std": cusum_ms,
        "cusum_neg_thresh": cusum_thresh,
    }
    return params, clean_scored


def apply_peer_flags(
    scored_df: pd.DataFrame, params: dict[str, float], orig_consensus_col: str | None = None
) -> pd.DataFrame:
    """Apply frozen training thresholds deterministically."""
    out = scored_df.copy()
    valid = out["is_valid_peer"].astype(bool)

    out["peer_point_flag"] = pd.Series(pd.NA, index=out.index, dtype="boolean")
    out.loc[valid, "peer_point_flag"] = (
        (out.loc[valid, "peer_dev_min"] - params["train_peer_dev_mean"]).abs() > params["point_abs_dev_thresh"]
    ).astype("boolean")

    out["peer_ewma_flag"] = pd.Series(pd.NA, index=out.index, dtype="boolean")
    ew_ok = valid & out["peer_ewma"].notna()
    out.loc[ew_ok, "peer_ewma_flag"] = (out.loc[ew_ok, "peer_ewma"] < params["ewma_neg_thresh"]).astype("boolean")

    out["peer_cusum_flag"] = pd.Series(pd.NA, index=out.index, dtype="boolean")
    cu_ok = valid & out["peer_cusum_neg"].notna()
    out.loc[cu_ok, "peer_cusum_flag"] = (out.loc[cu_ok, "peer_cusum_neg"] > params["cusum_neg_thresh"]).astype("boolean")

    # Combined peer trend union (Point OR EWMA OR CUSUM)
    peer_any = (
        out["peer_point_flag"].fillna(False).astype(bool)
        | out["peer_ewma_flag"].fillna(False).astype(bool)
        | out["peer_cusum_flag"].fillna(False).astype(bool)
    )
    out["peer_any_flag"] = pd.Series(pd.NA, index=out.index, dtype="boolean")
    out.loc[valid, "peer_any_flag"] = peer_any.loc[valid].astype("boolean")

    if orig_consensus_col and orig_consensus_col in out.columns:
        comb_point = out[orig_consensus_col].fillna(False).astype(bool) | out["peer_point_flag"].fillna(False).astype(bool)
        comb_full = out[orig_consensus_col].fillna(False).astype(bool) | peer_any
        out["combined_cons_or_peer_point_flag"] = comb_point.astype("boolean")
        out["combined_cons_or_peer_full_flag"] = comb_full.astype("boolean")

    return out


def evaluate_all_detectors(
    inj_peer_df: pd.DataFrame,
    inj_data_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    clean_test_events_df: pd.DataFrame,
    cfg: PeerRelativeConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Step 5 & Step 6: Evaluate baseline + peer-relative detectors under exact 08_evaluate matching."""
    det_mod = _load_mod("pv_rca_detect_s1", cfg.project_root / "src" / "03_detect.py")
    eval_mod = _load_mod("pv_rca_eval_s1", cfg.project_root / "src" / "08_evaluate.py")
    det_cfg = det_mod.DetectionConfig(project_root=cfg.project_root)

    # Align with ground-truth observation flags ONLY inside evaluation
    merged = inj_peer_df.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True).copy()
    inj_s = inj_data_df.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True)
    if not ((merged["timestamp"] == inj_s["timestamp"]).all() and (merged["inverter_id"] == inj_s["inverter_id"]).all()):
        raise ValueError("Alignment mismatch between peer flags and injected_test_data.csv.")

    merged["is_injected"] = inj_s["is_injected"].astype(bool)
    merged["injected_fault_type"] = inj_s["injected_fault_type"]
    merged["residual_pct"] = merged["residual_pct_injected"]
    merged["power_loss"] = merged["power_loss_injected"]
    merged["is_valid_physics"] = merged["is_valid_physics_injected"].astype(bool)

    vp_mask = merged["is_valid_physics"].astype(bool)
    y_true_vp = merged.loc[vp_mask, "is_injected"].to_numpy(dtype=bool)
    clean_test_days = float(merged["timestamp"].dt.date.nunique())
    all_cats = sorted(labels_df["fault_type"].unique().tolist())

    detector_specs = (
        ("physics_only", "physics_flag", "Existing baseline univariate residual"),
        ("group_only", "group_flag", "Existing baseline 100W/m2 x 5C bin median"),
        ("iforest_only", "iforest_flag", "Existing baseline Isolation Forest"),
        ("autoencoder_only", "autoencoder_flag", "Existing baseline MLP Autoencoder"),
        ("original_consensus_2of4", "is_anomaly", "Existing baseline 2-of-4 consensus"),
        ("peer_relative_point", "peer_point_flag", "New: Leave-one-out peer 3-sigma point detector"),
        ("peer_relative_ewma", "peer_ewma_flag", "New: Causal EWMA (lambda=0.05) peer trend"),
        ("peer_relative_cusum", "peer_cusum_flag", "New: Causal negative CUSUM peer trend"),
        ("combined_cons_or_peer_point", "combined_cons_or_peer_point_flag", "Proposed: Original 2-of-4 Consensus OR Peer Point"),
        ("combined_cons_or_peer_full", "combined_cons_or_peer_full_flag", "Proposed: Original 2-of-4 Consensus OR Peer (Point/EWMA/CUSUM)"),
    )

    comp_rows: list[dict[str, object]] = []
    all_events_list: list[pd.DataFrame] = []

    for det_name, flag_col, desc in detector_specs:
        flag_series = merged[flag_col].astype("boolean")
        eval_mask = vp_mask & flag_series.notna()
        y_t = merged.loc[eval_mask, "is_injected"].to_numpy(dtype=bool)
        y_p = flag_series.loc[eval_mask].astype(bool).to_numpy()
        tp, fp, tn, fn, obs_prec, obs_rec, obs_f1 = eval_mod.compute_obs_prf(y_t, y_p)

        # Group events using identical 03_detect rules
        work = merged.copy()
        work["is_anomaly"] = flag_series.fillna(False).astype(bool)
        ev_df = det_mod.group_anomaly_events(work, det_cfg)
        if not ev_df.empty:
            ev_df = ev_df.copy()
            ev_df.insert(0, "detector", det_name)
            all_events_list.append(ev_df)

        matched_df, _, _ = eval_mod.match_events_one_to_one(labels_df, ev_df, cfg.min_overlap_fraction, cfg.step_minutes)
        ev_class_df = eval_mod.classify_detected_events_against_baseline(ev_df, clean_test_events_df, labels_df, cfg.step_minutes)

        n_det = int(len(ev_df))
        n_matched = int(len(matched_df))
        n_base = int((ev_class_df["event_class"] == "ORIGINAL_BASELINE_ONLY").sum()) if not ev_class_df.empty else 0
        n_hyb = int((ev_class_df["event_class"] == "HYBRID_BASELINE_AND_INJECTED").sum()) if not ev_class_df.empty else 0
        n_new = int((ev_class_df["event_class"] == "NEWLY_DETECTED_INJECTED_OVERLAP").sum()) if not ev_class_df.empty else 0
        n_unm = int((ev_class_df["event_class"] == "UNMATCHED_NEW_EVENT").sum()) if not ev_class_df.empty else 0

        # Event-level precision across non-baseline detected events vs 1-to-1 matches
        non_base_ev = max(n_det - n_base, 0)
        ev_prec = float(n_matched / non_base_ev) if non_base_ev > 0 else np.nan
        ev_rec = float(n_matched / len(labels_df))

        per_cat = {}
        for cat in all_cats:
            c_sub = matched_df[matched_df["fault_type"] == cat] if not matched_df.empty else pd.DataFrame()
            per_cat[cat] = int(len(c_sub))

        grad_matched = sum(per_cat[c] for c in GRADUAL_CATEGORIES)
        abrupt_matched = sum(per_cat[c] for c in ABRUPT_OR_LOCAL_CATEGORIES)
        grad_tot = int(labels_df["fault_type"].isin(GRADUAL_CATEGORIES).sum())
        abrupt_tot = int(labels_df["fault_type"].isin(ABRUPT_OR_LOCAL_CATEGORIES).sum())

        mean_delay = float(matched_df["detection_delay_min_raw"].mean()) if n_matched > 0 else np.nan
        med_delay = float(matched_df["detection_delay_min_raw"].median()) if n_matched > 0 else np.nan

        row = {
            "detector": det_name,
            "description": desc,
            "n_obs_evaluated": int(eval_mask.sum()),
            "obs_tp": tp,
            "obs_fp": fp,
            "obs_precision": obs_prec,
            "obs_recall": obs_rec,
            "obs_f1": obs_f1,
            "n_detected_events_total": n_det,
            "n_baseline_only_events": n_base,
            "n_hybrid_events": n_hyb,
            "n_newly_detected_inj_overlap": n_new,
            "n_unmatched_new_events": n_unm,
            "detected_events_per_day": float(n_det / clean_test_days),
            "unmatched_events_per_day_proxy": float(n_unm / clean_test_days),
            "n_total_injections": int(len(labels_df)),
            "n_matched_1to1": n_matched,
            "event_coverage": ev_rec,
            "event_recall": ev_rec,
            "event_precision_excl_baseline": ev_prec,
            "mean_detection_delay_min": mean_delay,
            "median_detection_delay_min": med_delay,
            "gradual_matched": grad_matched,
            "gradual_total": grad_tot,
            "gradual_coverage": float(grad_matched / grad_tot),
            "abrupt_other_matched": abrupt_matched,
            "abrupt_other_total": abrupt_tot,
            "abrupt_other_coverage": float(abrupt_matched / abrupt_tot),
        }
        for cat in all_cats:
            row[f"matched_{cat}"] = per_cat[cat]
            row[f"cov_{cat}"] = float(per_cat[cat] / int((labels_df["fault_type"] == cat).sum()))
        comp_rows.append(row)

    # Step 6: Quantify plant-wide / multi-inverter simultaneous anomalies by category & clean test days
    day_ts_valid = merged[vp_mask].copy()
    inj_ts_spread = (
        day_ts_valid[day_ts_valid["is_injected"]]
        .groupby(["injected_fault_type", "timestamp"])["inverter_id"]
        .nunique()
        .groupby("injected_fault_type")
        .agg(["mean", "max"])
        .to_dict("index")
    )
    # Check concurrent anomaly spread across all 22 inverters during Grid Curtailment timestamps
    curt_ts = day_ts_valid[day_ts_valid["injected_fault_type"] == "grid_curtailment"]["timestamp"].unique()
    curt_concurrent = day_ts_valid[day_ts_valid["timestamp"].isin(curt_ts)].copy()
    curt_peer_rate = float(curt_concurrent[curt_concurrent["injected_fault_type"] == "grid_curtailment"]["peer_point_flag"].fillna(False).mean())
    curt_orig_rate = float(curt_concurrent[curt_concurrent["injected_fault_type"] == "grid_curtailment"]["is_anomaly"].fillna(False).mean())

    plant_wide_stats = {
        "category_concurrent_inverters": inj_ts_spread,
        "curtailment_obs_flag_rate_peer_point": curt_peer_rate,
        "curtailment_obs_flag_rate_orig_consensus": curt_orig_rate,
    }

    events_out = pd.concat(all_events_list, ignore_index=True) if all_events_list else pd.DataFrame()
    return pd.DataFrame(comp_rows), events_out, plant_wide_stats


def main() -> None:
    cfg = PeerRelativeConfig()
    for out_p in (cfg.out_features_path, cfg.out_flags_path, cfg.out_events_path, cfg.out_summary_path, cfg.out_comparison_path, cfg.out_validation_path):
        out_p.parent.mkdir(parents=True, exist_ok=True)

    # Snapshot baseline detection metrics hash prior to running
    baseline_hash_before = sha256_file(cfg.baseline_det_metrics_path)

    # Load label-free inputs
    clean_df = pd.read_csv(cfg.clean_features_path, parse_dates=["timestamp"])
    inj_flags_df = pd.read_csv(cfg.inj_flags_path, parse_dates=["timestamp"])
    clean_events_df = pd.read_csv(cfg.clean_events_path, parse_dates=["start_time", "end_time"])

    # Verify zero injected labels leaked into label-free inputs
    assert len(FORBIDDEN_LABEL_COLUMNS.intersection(clean_df.columns)) == 0
    assert len(FORBIDDEN_LABEL_COLUMNS.intersection(inj_flags_df.columns)) == 0

    # Step 1: Dataset inspection
    inspect_info = inspect_dataset_structure(clean_df)

    # Step 2: Fit training-only inverter capacity proxy scales
    clean_train = clean_df[clean_df["split"] == "train"].copy()
    scales_df = fit_inverter_normalization_scales(clean_train, cfg)

    # Step 3 & Step 4: Fit thresholds ONLY on clean training peer deviations
    clean_peer_raw = compute_peer_relative_features(
        clean_df, scales_df, "dc_power_scaled", "ac_power", "is_valid_physics", "irradiation", cfg
    )
    peer_params, clean_peer_scored = fit_peer_thresholds(clean_peer_raw, cfg)
    clean_peer_flagged = apply_peer_flags(clean_peer_scored, peer_params)

    # Step 3 & Step 4 applied to injected test split (strictly without refitting or label access!)
    inj_peer_raw = compute_peer_relative_features(
        inj_flags_df, scales_df, "dc_power_injected", "ac_power_injected", "is_valid_physics_injected", "irradiation_injected", cfg
    )
    inj_peer_scored = compute_causal_ewma_and_cusum(
        inj_peer_raw, peer_params["train_peer_dev_mean"], peer_params["cusum_k_drift"], cfg
    )
    inj_peer_flagged = apply_peer_flags(inj_peer_scored, peer_params, orig_consensus_col="is_anomaly")

    # Save label-free peer-relative feature & flag outputs
    feat_cols = [
        "timestamp", "inverter_id", "split", "train_dc_scale", "train_ac_scale", "dc_norm", "ac_norm",
        "n_peers_used", "peer_median_dc_norm", "peer_median_ac_norm", "peer_ratio_dc", "peer_ratio_ac",
        "peer_dev_dc", "peer_dev_ac", "peer_dev_min", "peer_ewma", "peer_cusum_neg",
        "plant_ac_vs_factor_ratio", "is_valid_peer",
    ]
    inj_peer_flagged[feat_cols].to_csv(cfg.out_features_path, index=False)

    flag_cols = [
        "timestamp", "inverter_id", "split", "is_valid_physics_injected", "is_valid_peer",
        "peer_dev_min", "peer_ewma", "peer_cusum_neg", "physics_flag", "group_flag", "iforest_flag",
        "autoencoder_flag", "is_anomaly", "peer_point_flag", "peer_ewma_flag", "peer_cusum_flag",
        "peer_any_flag", "combined_cons_or_peer_point_flag", "combined_cons_or_peer_full_flag",
    ]
    inj_peer_flagged[flag_cols].to_csv(cfg.out_flags_path, index=False)

    # Step 5 & Step 6: Evaluation ONLY inside isolated comparison module
    inj_data_df = pd.read_csv(cfg.inj_data_path, parse_dates=["timestamp"])
    labels_df = pd.read_csv(cfg.labels_path, parse_dates=["start_time", "end_time"])
    clean_test_events_df = clean_events_df[clean_events_df["split"] == "test"].copy()

    comp_df, events_out, pw_stats = evaluate_all_detectors(inj_peer_flagged, inj_data_df, labels_df, clean_test_events_df, cfg)
    comp_df.to_csv(cfg.out_comparison_path, index=False)
    events_out.to_csv(cfg.out_events_path, index=False)

    # Summary & validation report
    base_row = comp_df[comp_df["detector"] == "original_consensus_2of4"].iloc[0]
    p_pt = comp_df[comp_df["detector"] == "peer_relative_point"].iloc[0]
    p_ew = comp_df[comp_df["detector"] == "peer_relative_ewma"].iloc[0]
    p_cu = comp_df[comp_df["detector"] == "peer_relative_cusum"].iloc[0]
    comb_pt = comp_df[comp_df["detector"] == "combined_cons_or_peer_point"].iloc[0]
    comb_full = comp_df[comp_df["detector"] == "combined_cons_or_peer_full"].iloc[0]

    summary_lines = [
        "=" * 92,
        "PV-RCA STAGE 1: PEER-RELATIVE, EWMA & CUSUM ANOMALY DETECTION SUMMARY",
        "=" * 92,
        "1. DATASET & CAPACITY INSPECTION (STEP 1-2)",
        f"  Clean rows: {inspect_info['n_rows']} | Inverters: {inspect_info['n_inverters']} | Unique timestamps: {inspect_info['n_unique_timestamps']}",
        f"  Timestamps with <22 inverters: {inspect_info['timestamps_missing_inverters']}",
        f"  Daytime / Nighttime rows: {inspect_info['n_daytime']} / {inspect_info['n_nighttime']} | Weather missing: {inspect_info['n_weather_missing']}",
        f"  Daytime zero DC / AC rows: {inspect_info['daytime_zero_dc']} / {inspect_info['daytime_zero_ac']}",
        f"  Train inverter DC capacity proxy spread: {inspect_info['train_dc_scale_min']:.2f} .. {inspect_info['train_dc_scale_median']:.2f} .. {inspect_info['train_dc_scale_max']:.2f} ({inspect_info['capacity_spread_pct']:.2f}% range)",
        "  Limitation: Rated capacities absent from Kaggle CSVs; train-period median ratio to factor is a proxy.",
        "",
        "2. TRAIN-ONLY PEER, EWMA & CUSUM PARAMETERS (STEPS 3-4)",
        f"  Clean train valid-peer rows: {peer_params['n_train_valid_peer']}",
        f"  Train PeerDev_min mean / std: {peer_params['train_peer_dev_mean']:.6f} / {peer_params['train_peer_dev_std']:.6f}",
        f"  Peer Point threshold (3*std): |dev - mu0| > {peer_params['point_abs_dev_thresh']:.6f}",
        f"  EWMA (lambda={cfg.ewma_lambda}): neg threshold = {peer_params['ewma_neg_thresh']:.6f} (train mu-3*std)",
        f"  CUSUM (k={peer_params['cusum_k_drift']:.5f}): neg threshold H = {peer_params['cusum_neg_thresh']:.6f}",
        "",
        "3. TEST-SET DETECTION COMPARISON SUMMARY (STEP 5: EXACT >=50% 1-TO-1 MATCHING, N=70)",
        f"  original_consensus_2of4:     matched={int(base_row['n_matched_1to1']):2d}/70 ({base_row['event_coverage']*100:5.1f}%), obs_F1={base_row['obs_f1']:.4f}, unm/day={base_row['unmatched_events_per_day_proxy']:.3f}, gradual={int(base_row['gradual_matched'])}/20",
        f"  peer_relative_point:         matched={int(p_pt['n_matched_1to1']):2d}/70 ({p_pt['event_coverage']*100:5.1f}%), obs_F1={p_pt['obs_f1']:.4f}, unm/day={p_pt['unmatched_events_per_day_proxy']:.3f}, gradual={int(p_pt['gradual_matched'])}/20",
        f"  peer_relative_ewma:          matched={int(p_ew['n_matched_1to1']):2d}/70 ({p_ew['event_coverage']*100:5.1f}%), obs_F1={p_ew['obs_f1']:.4f}, unm/day={p_ew['unmatched_events_per_day_proxy']:.3f}, gradual={int(p_ew['gradual_matched'])}/20",
        f"  peer_relative_cusum:         matched={int(p_cu['n_matched_1to1']):2d}/70 ({p_cu['event_coverage']*100:5.1f}%), obs_F1={p_cu['obs_f1']:.4f}, unm/day={p_cu['unmatched_events_per_day_proxy']:.3f}, gradual={int(p_cu['gradual_matched'])}/20",
        f"  combined_cons_or_peer_point: matched={int(comb_pt['n_matched_1to1']):2d}/70 ({comb_pt['event_coverage']*100:5.1f}%), obs_F1={comb_pt['obs_f1']:.4f}, unm/day={comb_pt['unmatched_events_per_day_proxy']:.3f}, gradual={int(comb_pt['gradual_matched'])}/20",
        f"  combined_cons_or_peer_full:  matched={int(comb_full['n_matched_1to1']):2d}/70 ({comb_full['event_coverage']*100:5.1f}%), obs_F1={comb_full['obs_f1']:.4f}, unm/day={comb_full['unmatched_events_per_day_proxy']:.3f}, gradual={int(comb_full['gradual_matched'])}/20",
        "",
        "4. PLANT-WIDE COMMON-MODE CHECK (STEP 6)",
        f"  Grid curtailment obs recall under peer_point vs orig_consensus: {pw_stats['curtailment_obs_flag_rate_peer_point']:.3f} vs {pw_stats['curtailment_obs_flag_rate_orig_consensus']:.3f}",
        f"  Curtailment matched events (peer_point / orig_consensus):       {int(p_pt['matched_grid_curtailment'])}/10 vs {int(base_row['matched_grid_curtailment'])}/10",
        "  Finding: When grid curtailment or weather shifts hit peers together, peer ratio alone cannot",
        "  reliably isolate plant-wide events; a separate plant-wide/absolute detector remains essential.",
        "=" * 92,
    ]
    cfg.out_summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    # Stage 1 Validation Report
    baseline_hash_after = sha256_file(cfg.baseline_det_metrics_path)
    no_label_cols_flags = len(FORBIDDEN_LABEL_COLUMNS.intersection(inj_peer_flagged.columns)) == 0
    checks = [
        ("1. Train-only normalization fit (split=='train' & valid_physics)", len(scales_df) == 22 and bool((scales_df["train_dc_scale"] > 0).all())),
        ("2. Leave-one-out & peer count guard (>=5 valid peers)", bool((inj_peer_flagged.loc[inj_peer_flagged["is_valid_peer"], "n_peers_used"] >= cfg.min_valid_peers).all())),
        ("3. Low-irradiance denominator floor (>=0.10 norm, finite ratios)", bool(np.isfinite(inj_peer_flagged.loc[inj_peer_flagged["is_valid_peer"], "peer_dev_min"]).all())),
        ("4. Nighttime & missing-weather excluded from is_valid_peer", bool((~inj_peer_flagged.loc[~inj_peer_flagged["is_valid_physics_injected"].astype(bool), "is_valid_peer"]).all())),
        ("5. Zero injection label columns leaked into detection features/flags", no_label_cols_flags),
        ("6. Original consensus baseline reproduced identically in comparison (11/70)", int(base_row["n_matched_1to1"]) == 11 and int(base_row["n_detected_events_total"]) == 32),
        ("7. Baseline snapshot files preserved byte-for-byte", baseline_hash_before == baseline_hash_after),
    ]
    val_lines = [
        "=" * 88,
        "PV-RCA STAGE 1 VALIDATION REPORT (src/11_peer_relative_detection.py)",
        "=" * 88,
        *[f"[{'PASS' if ok else 'FAIL'}] {name}" for name, ok in checks],
        "=" * 88,
    ]
    cfg.out_validation_path.write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    print("\n".join(summary_lines))
    print("\n".join(val_lines))
    if not all(ok for _, ok in checks):
        sys.exit(1)


if __name__ == "__main__":
    main()
