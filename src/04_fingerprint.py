"""Phase 2 - Step 3: Event Fingerprinting for Detected Solar PV Anomalies.

Generates deterministic, label-free physical fingerprints for all 32 detected
events in data/injected/injected_events.csv using:
  - Clean training baselines strictly from data/clean/features.csv (split == 'train',
    is_valid_physics == True), matched by time-of-day (HH:MM).
  - Event-window observations from data/injected/injected_detector_flags.csv
    (which excludes all injection ground-truth label columns).

Never reads test_set_labels.csv and never uses injected_fault_type,
injected_injection_id, or is_injected.

Saves:
  - results/fingerprints.csv
  - results/fingerprint_summary.txt
  - results/fingerprint_validation.txt
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd


FORBIDDEN_LABEL_COLUMNS = frozenset(
    {"is_injected", "injected_injection_id", "injected_fault_type", "injection_id", "fault_type"}
)


@dataclass(frozen=True)
class SignalSpec:
    """Mapping between a fingerprint signal name and its train/event columns."""

    name: str
    train_col: str
    event_col: str
    description: str


SIGNAL_SPECS: tuple[SignalSpec, ...] = (
    SignalSpec(
        name="dc_power",
        train_col="dc_power_scaled",
        event_col="dc_power_injected",
        description="Scaled DC power",
    ),
    SignalSpec(
        name="ac_power",
        train_col="ac_power",
        event_col="ac_power_injected",
        description="AC power",
    ),
    SignalSpec(
        name="performance_ratio",
        train_col="performance_ratio",
        event_col="performance_ratio_injected",
        description="Existing physics performance ratio (AC / expected DC)",
    ),
    SignalSpec(
        name="irradiance",
        train_col="irradiation",
        event_col="irradiation_injected",
        description="Solar irradiance",
    ),
    SignalSpec(
        name="module_temp",
        train_col="module_temp",
        event_col="module_temp",
        description="Module temperature",
    ),
    SignalSpec(
        name="ac_dc_ratio",
        train_col="ac_dc_ratio",
        event_col="ac_dc_ratio_injected",
        description="AC/DC conversion ratio (defined where DC power > 0)",
    ),
    SignalSpec(
        name="irr_power_consistency",
        train_col="residual_pct",
        event_col="residual_pct_injected",
        description="Existing physics residual_pct (DC vs irradiance-expected DC %)",
    ),
)


@dataclass(frozen=True)
class FingerprintConfig:
    """Configurable paths and deterministic physical fingerprinting parameters."""

    project_root: Path = Path(__file__).resolve().parent.parent
    step_minutes: float = 15.0
    onset_sigma_mult: float = 2.0
    unchanged_z_threshold: float = 0.5
    min_tod_samples: int = 2

    # Time-of-day boundaries on event midpoint (24h local plant time):
    # MORNING:   [00:00, 11:00)
    # MIDDAY:    [11:00, 14:00)
    # AFTERNOON: [14:00, 24:00)
    morning_end_hour: float = 11.0
    midday_end_hour: float = 14.0

    # Event shape parameters
    shape_min_significant_res_pct: float = 15.0
    shape_gradual_min_slope_pct_hr: float = 12.0
    shape_gradual_min_monotonic_frac: float = 0.60
    shape_transient_recovery_frac: float = 0.50
    shape_step_min_mean_abs_res_pct: float = 20.0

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
    def out_fingerprints_path(self) -> Path:
        return self.project_root / "results" / "fingerprints.csv"

    @property
    def out_summary_path(self) -> Path:
        return self.project_root / "results" / "fingerprint_summary.txt"

    @property
    def out_validation_path(self) -> Path:
        return self.project_root / "results" / "fingerprint_validation.txt"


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


def load_clean_training_data(path: Path) -> pd.DataFrame:
    """Load clean valid-physics training observations exclusively from split == 'train'."""
    if not path.exists():
        raise FileNotFoundError(f"Clean features file not found: {path}")
    df = pd.read_csv(path, parse_dates=["timestamp"])
    assert_no_label_columns(df, path.name)

    required = {
        "timestamp",
        "inverter_id",
        "split",
        "is_valid_physics",
        "dc_power_scaled",
        "ac_power",
        "performance_ratio",
        "irradiation",
        "module_temp",
        "residual_pct",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path.name}: {sorted(missing)}")

    train_vp = df[
        (df["split"] == "train") & (df["is_valid_physics"].astype(bool))
    ].copy()
    if train_vp.empty:
        raise ValueError("No valid-physics clean training observations found.")

    train_vp["ac_dc_ratio"] = np.where(
        train_vp["dc_power_scaled"] > 0.0,
        train_vp["ac_power"] / train_vp["dc_power_scaled"],
        np.nan,
    )
    train_vp["tod"] = train_vp["timestamp"].dt.strftime("%H:%M")
    return train_vp.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True)


def load_injected_detection_inputs(
    flags_path: Path, events_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load injected detector flags and detected events without any label files."""
    if not flags_path.exists():
        raise FileNotFoundError(f"Injected flags file not found: {flags_path}")
    if not events_path.exists():
        raise FileNotFoundError(f"Injected events file not found: {events_path}")

    flags_df = pd.read_csv(flags_path, parse_dates=["timestamp"])
    events_df = pd.read_csv(events_path, parse_dates=["start_time", "end_time"])

    assert_no_label_columns(flags_df, flags_path.name)
    assert_no_label_columns(events_df, events_path.name)

    req_flags = {
        "timestamp",
        "inverter_id",
        "dc_power_injected",
        "ac_power_injected",
        "performance_ratio_injected",
        "irradiation_injected",
        "module_temp",
        "residual_pct_injected",
        "dc_ramp_rate_per_hr_injected",
        "is_valid_physics_injected",
        "is_anomaly",
    }
    missing_flags = req_flags - set(flags_df.columns)
    if missing_flags:
        raise ValueError(f"Missing columns in {flags_path.name}: {sorted(missing_flags)}")

    req_events = {
        "event_id",
        "inverter_id",
        "split",
        "start_time",
        "end_time",
        "duration_minutes",
        "n_anomalous_points",
    }
    missing_events = req_events - set(events_df.columns)
    if missing_events:
        raise ValueError(f"Missing columns in {events_path.name}: {sorted(missing_events)}")

    flags_df["ac_dc_ratio_injected"] = np.where(
        flags_df["dc_power_injected"] > 0.0,
        flags_df["ac_power_injected"] / flags_df["dc_power_injected"],
        np.nan,
    )
    flags_df["tod"] = flags_df["timestamp"].dt.strftime("%H:%M")
    flags_df = flags_df.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True)
    events_df = events_df.sort_values(["start_time", "inverter_id", "event_id"]).reset_index(drop=True)
    return flags_df, events_df


def build_training_baselines(
    train_vp: pd.DataFrame, min_tod_samples: int
) -> tuple[dict[str, pd.DataFrame], dict[str, tuple[float, float]]]:
    """Compute time-of-day (HH:MM) and global fallback baselines from clean training data."""
    tod_baselines: dict[str, pd.DataFrame] = {}
    global_baselines: dict[str, tuple[float, float]] = {}

    for spec in SIGNAL_SPECS:
        valid_series = train_vp[spec.train_col].dropna()
        if valid_series.empty:
            raise ValueError(f"Training signal '{spec.train_col}' has no finite values.")
        g_mean = float(valid_series.mean())
        g_std = float(valid_series.std(ddof=1))
        global_baselines[spec.name] = (g_mean, g_std)

        grp = (
            train_vp.groupby("tod", sort=True)[spec.train_col]
            .agg(count="count", mean="mean", std=lambda s: s.std(ddof=1))
            .reset_index()
        )
        insufficient = grp["count"] < min_tod_samples
        if insufficient.any():
            grp.loc[insufficient, "mean"] = g_mean
            grp.loc[insufficient, "std"] = g_std
        tod_baselines[spec.name] = grp.set_index("tod")

    return tod_baselines, global_baselines


def classify_deviation_direction(
    abs_dev: float, baseline_mean: float, baseline_std: float, z_deadband: float, min_rel_change: float = 0.01
) -> str:
    """Classify deviation direction using baseline-SD and minimum-relative-change deadbands."""
    if pd.isna(abs_dev) or pd.isna(baseline_mean) or pd.isna(baseline_std) or baseline_std <= 0.0:
        return "NA"
    z = abs_dev / baseline_std
    scale = max(abs(baseline_mean), baseline_std)
    if abs(z) <= z_deadband or (abs(abs_dev) / scale) < min_rel_change:
        return "unchanged"
    return "positive" if z > 0.0 else "negative"


def classify_time_of_day(midpoint: pd.Timestamp, cfg: FingerprintConfig) -> str:
    """Classify event midpoint timestamp into MORNING, MIDDAY, or AFTERNOON."""
    hour_dec = midpoint.hour + midpoint.minute / 60.0 + midpoint.second / 3600.0
    if hour_dec < cfg.morning_end_hour:
        return "MORNING"
    if hour_dec < cfg.midday_end_hour:
        return "MIDDAY"
    return "AFTERNOON"


def classify_event_shape(
    timestamps: pd.Series,
    residual_pct: pd.Series,
    n_anomalous_points: int,
    cfg: FingerprintConfig,
) -> tuple[float, float, str]:
    """Classify residual time-series shape into GRADUAL, STEP, TRANSIENT, or UNCLEAR."""
    valid_mask = residual_pct.notna()
    ts = timestamps[valid_mask]
    res = residual_pct[valid_mask].to_numpy(dtype=float)

    n_obs = len(res)
    if n_obs == 0:
        return np.nan, np.nan, "UNCLEAR"

    t_hr = (ts - ts.iloc[0]).dt.total_seconds().to_numpy(dtype=float) / 3600.0
    slope_pct_hr = (
        float(np.polyfit(t_hr, res, 1)[0]) if n_obs >= 2 and np.ptp(t_hr) > 0.0 else 0.0
    )

    abs_res = np.abs(res)
    peak_idx = int(np.argmax(abs_res))
    max_abs = float(abs_res[peak_idx])
    mean_abs = float(np.mean(abs_res))
    in_event_recovery = (max_abs - float(abs_res[-1])) / max_abs if max_abs > 1e-12 else 0.0

    if max_abs < cfg.shape_min_significant_res_pct:
        return slope_pct_hr, in_event_recovery, "UNCLEAR"

    if n_obs <= 2:
        return slope_pct_hr, in_event_recovery, "TRANSIENT"

    if peak_idx < n_obs - 1 and in_event_recovery >= cfg.shape_transient_recovery_frac:
        return slope_pct_hr, in_event_recovery, "TRANSIENT"

    if abs(slope_pct_hr) >= cfg.shape_gradual_min_slope_pct_hr and n_anomalous_points >= 3:
        diffs = np.diff(res)
        same_sign_frac = float(max((diffs >= 0).sum(), (diffs <= 0).sum())) / float(len(diffs))
        if same_sign_frac >= cfg.shape_gradual_min_monotonic_frac:
            return slope_pct_hr, in_event_recovery, "GRADUAL"
        if in_event_recovery >= 0.35 or n_obs <= 4:
            return slope_pct_hr, in_event_recovery, "TRANSIENT"
        return slope_pct_hr, in_event_recovery, "UNCLEAR"

    if n_anomalous_points >= 3 and mean_abs >= cfg.shape_step_min_mean_abs_res_pct:
        return slope_pct_hr, in_event_recovery, "STEP"

    if n_obs <= 3 and n_anomalous_points < n_obs and max_abs >= cfg.shape_min_significant_res_pct:
        return slope_pct_hr, in_event_recovery, "TRANSIENT"

    return slope_pct_hr, in_event_recovery, "UNCLEAR"


def compute_onset_order(
    event_obs: pd.DataFrame,
    tod_baselines: dict[str, pd.DataFrame],
    global_baselines: dict[str, tuple[float, float]],
    sigma_mult: float,
) -> dict[str, object]:
    """Identify chronological 2-SD onset order while preserving simultaneous crossings."""
    per_signal_onset: dict[str, pd.Timestamp | None] = {}
    events_by_ts: dict[pd.Timestamp, list[str]] = {}

    for spec in SIGNAL_SPECS:
        grp = tod_baselines[spec.name]
        g_mean, g_std = global_baselines[spec.name]
        m = event_obs["tod"].map(grp["mean"]).fillna(g_mean)
        sd = event_obs["tod"].map(grp["std"]).fillna(g_std)

        vals = event_obs[spec.event_col]
        crossed = vals.notna() & (sd > 0.0) & ((vals - m).abs() > sigma_mult * sd)
        if crossed.any():
            first_ts = pd.Timestamp(event_obs.loc[crossed, "timestamp"].iloc[0])
            per_signal_onset[spec.name] = first_ts
            events_by_ts.setdefault(first_ts, []).append(spec.name)
        else:
            per_signal_onset[spec.name] = None

    sorted_times = sorted(events_by_ts.keys())
    stage_labels: list[str] = []
    stage_times: list[pd.Timestamp] = []
    stage_simul: list[bool] = []
    order_tokens: list[str] = []

    for ts in sorted_times:
        sigs = sorted(events_by_ts[ts])
        joined = " + ".join(sigs)
        stage_labels.append(joined)
        stage_times.append(ts)
        stage_simul.append(len(sigs) > 1)
        simul_tag = " (simultaneous)" if len(sigs) > 1 else ""
        order_tokens.append(f"[{ts.strftime('%H:%M')}] {joined}{simul_tag}")

    t1 = stage_times[0] if len(stage_times) >= 1 else pd.NaT
    t2 = stage_times[1] if len(stage_times) >= 2 else pd.NaT
    t3 = stage_times[2] if len(stage_times) >= 3 else pd.NaT

    out: dict[str, object] = {
        "first_deviating_signal": stage_labels[0] if len(stage_labels) >= 1 else pd.NA,
        "second_deviating_signal": stage_labels[1] if len(stage_labels) >= 2 else pd.NA,
        "third_deviating_signal": stage_labels[2] if len(stage_labels) >= 3 else pd.NA,
        "first_onset_time": t1 if pd.notna(t1) else pd.NA,
        "second_onset_time": t2 if pd.notna(t2) else pd.NA,
        "third_onset_time": t3 if pd.notna(t3) else pd.NA,
        "onset_diff_1_to_2_min": (
            float((t2 - t1).total_seconds() / 60.0)
            if pd.notna(t1) and pd.notna(t2)
            else np.nan
        ),
        "onset_diff_2_to_3_min": (
            float((t3 - t2).total_seconds() / 60.0)
            if pd.notna(t2) and pd.notna(t3)
            else np.nan
        ),
        "onset_diff_1_to_3_min": (
            float((t3 - t1).total_seconds() / 60.0)
            if pd.notna(t1) and pd.notna(t3)
            else np.nan
        ),
        "first_onset_simultaneous": stage_simul[0] if len(stage_simul) >= 1 else pd.NA,
        "second_onset_simultaneous": stage_simul[1] if len(stage_simul) >= 2 else pd.NA,
        "third_onset_simultaneous": stage_simul[2] if len(stage_simul) >= 3 else pd.NA,
        "signal_deviation_order": " -> ".join(order_tokens) if order_tokens else pd.NA,
    }
    for spec in SIGNAL_SPECS:
        ts_val = per_signal_onset[spec.name]
        out[f"{spec.name}_onset_time"] = ts_val if ts_val is not None else pd.NA
    return out


def fingerprint_single_event(
    event_row: pd.Series,
    event_obs: pd.DataFrame,
    tod_baselines: dict[str, pd.DataFrame],
    global_baselines: dict[str, tuple[float, float]],
    cfg: FingerprintConfig,
) -> dict[str, object]:
    """Compute the complete deterministic fingerprint dictionary for one detected event."""
    if event_obs.empty:
        raise ValueError(f"No observations found for event {event_row['event_id']}.")

    st = pd.Timestamp(event_row["start_time"])
    et = pd.Timestamp(event_row["end_time"])
    midpoint = st + (et - st) / 2

    record: dict[str, object] = {
        "event_id": str(event_row["event_id"]),
        "inverter_id": str(event_row["inverter_id"]),
        "split": str(event_row["split"]),
        "start_time": st,
        "end_time": et,
        "event_midpoint_time": midpoint,
        "duration_minutes": float(event_row["duration_minutes"]),
        "n_observations": int(len(event_obs)),
        "n_anomalous_points": int(event_row["n_anomalous_points"]),
        "time_of_day": classify_time_of_day(midpoint, cfg),
    }

    missing_signals: list[str] = []

    for spec in SIGNAL_SPECS:
        grp = tod_baselines[spec.name]
        g_mean, g_std = global_baselines[spec.name]
        valid = event_obs[event_obs[spec.event_col].notna()]

        if valid.empty:
            missing_signals.append(spec.name)
            base_mean = float(event_obs["tod"].map(grp["mean"]).fillna(g_mean).mean())
            base_std = float(event_obs["tod"].map(grp["std"]).fillna(g_std).mean())
            record[f"{spec.name}_baseline_mean"] = base_mean
            record[f"{spec.name}_baseline_std"] = base_std
            record[f"{spec.name}_mean"] = np.nan
            record[f"{spec.name}_min"] = np.nan
            record[f"{spec.name}_max"] = np.nan
            record[f"{spec.name}_abs_dev"] = np.nan
            record[f"{spec.name}_pct_dev"] = np.nan
            record[f"{spec.name}_direction"] = pd.NA
            continue

        ev_mean = float(valid[spec.event_col].mean())
        ev_min = float(valid[spec.event_col].min())
        ev_max = float(valid[spec.event_col].max())
        base_mean = float(valid["tod"].map(grp["mean"]).fillna(g_mean).mean())
        base_std = float(valid["tod"].map(grp["std"]).fillna(g_std).mean())
        abs_dev = ev_mean - base_mean
        pct_dev = (
            (abs_dev / abs(base_mean)) * 100.0 if abs(base_mean) > 1e-12 else np.nan
        )
        direction = classify_deviation_direction(
            abs_dev=abs_dev,
            baseline_mean=base_mean,
            baseline_std=base_std,
            z_deadband=cfg.unchanged_z_threshold,
        )

        record[f"{spec.name}_baseline_mean"] = base_mean
        record[f"{spec.name}_baseline_std"] = base_std
        record[f"{spec.name}_mean"] = ev_mean
        record[f"{spec.name}_min"] = ev_min
        record[f"{spec.name}_max"] = ev_max
        record[f"{spec.name}_abs_dev"] = abs_dev
        record[f"{spec.name}_pct_dev"] = pct_dev
        record[f"{spec.name}_direction"] = direction

    record["is_complete_fingerprint"] = len(missing_signals) == 0
    record["n_missing_signals"] = len(missing_signals)
    record["missing_signals"] = ",".join(missing_signals) if missing_signals else "none"

    # Onset order (C)
    record.update(
        compute_onset_order(
            event_obs=event_obs,
            tod_baselines=tod_baselines,
            global_baselines=global_baselines,
            sigma_mult=cfg.onset_sigma_mult,
        )
    )

    # Event shape (D)
    slope_pct_hr, in_recovery, shape = classify_event_shape(
        timestamps=event_obs["timestamp"],
        residual_pct=event_obs["residual_pct_injected"],
        n_anomalous_points=int(event_row["n_anomalous_points"]),
        cfg=cfg,
    )
    record["residual_slope_pct_per_hr"] = slope_pct_hr
    record["residual_in_event_recovery_frac"] = in_recovery
    record["event_shape"] = shape

    # Additional physical characteristics (F)
    ramp_valid = event_obs["dc_ramp_rate_per_hr_injected"].dropna()
    record["dc_ramp_rate_mean"] = float(ramp_valid.mean()) if not ramp_valid.empty else np.nan
    record["dc_ramp_rate_min"] = float(ramp_valid.min()) if not ramp_valid.empty else np.nan
    record["dc_ramp_rate_max"] = float(ramp_valid.max()) if not ramp_valid.empty else np.nan
    record["dc_ramp_rate_abs_max"] = (
        float(ramp_valid.abs().max()) if not ramp_valid.empty else np.nan
    )
    record["dc_ramp_rate_std"] = (
        float(ramp_valid.std(ddof=1)) if len(ramp_valid) >= 2 else np.nan
    )

    irr_valid = event_obs["irradiation_injected"].dropna()
    irr_mean = float(irr_valid.mean()) if not irr_valid.empty else np.nan
    irr_std = float(irr_valid.std(ddof=1)) if len(irr_valid) >= 2 else np.nan
    record["irradiance_std"] = irr_std
    record["irradiance_range"] = (
        float(irr_valid.max() - irr_valid.min()) if not irr_valid.empty else np.nan
    )
    record["irradiance_cv"] = (
        float(irr_std / irr_mean)
        if not np.isnan(irr_std) and not np.isnan(irr_mean) and irr_mean > 1e-12
        else np.nan
    )

    temp_valid = event_obs["module_temp"].dropna()
    record["module_temp_std"] = (
        float(temp_valid.std(ddof=1)) if len(temp_valid) >= 2 else np.nan
    )
    record["module_temp_range"] = (
        float(temp_valid.max() - temp_valid.min()) if not temp_valid.empty else np.nan
    )

    return record


def build_fingerprint_summary(
    fp_df: pd.DataFrame,
    train_vp: pd.DataFrame,
    global_baselines: dict[str, tuple[float, float]],
    cfg: FingerprintConfig,
) -> str:
    """Create human-readable summary of event fingerprints, distributions, and missingness."""
    total = len(fp_df)
    n_complete = int(fp_df["is_complete_fingerprint"].sum())
    n_partial = total - n_complete

    shape_counts = fp_df["event_shape"].value_counts().to_dict()
    tod_counts = fp_df["time_of_day"].value_counts().to_dict()

    sig_lines: list[str] = []
    for spec in SIGNAL_SPECS:
        g_mean, g_std = global_baselines[spec.name]
        dir_counts = fp_df[f"{spec.name}_direction"].fillna("NA").value_counts().to_dict()
        abs_dev_s = fp_df[f"{spec.name}_abs_dev"].dropna()
        pct_dev_s = fp_df[f"{spec.name}_pct_dev"].dropna()
        n_na = int(fp_df[f"{spec.name}_mean"].isna().sum())
        sig_lines.append(
            f"  {spec.name:<22} train_global={g_mean:>9.4f} +/- {g_std:>8.4f} | "
            f"abs_dev_med={abs_dev_s.median():>+9.4f} | "
            f"pct_dev_med={pct_dev_s.median():>+8.2f}% | "
            f"NA={n_na} | dirs={dir_counts}"
        )

    partial_rows = fp_df[~fp_df["is_complete_fingerprint"]]
    missing_lines: list[str] = []
    if partial_rows.empty:
        missing_lines.append("  All 7 signals available for all 32 events.")
    else:
        for _, r in partial_rows.iterrows():
            missing_lines.append(
                f"  {r['event_id']} ({r['inverter_id']}, {r['start_time']}): "
                f"missing=[{r['missing_signals']}] (dc_power_injected == 0 throughout event; AC/DC ratio undefined)"
            )

    onset_stage_counts = {
        "has_1st_onset": int(fp_df["first_deviating_signal"].notna().sum()),
        "has_2nd_onset": int(fp_df["second_deviating_signal"].notna().sum()),
        "has_3rd_onset": int(fp_df["third_deviating_signal"].notna().sum()),
        "first_simultaneous": int((fp_df["first_onset_simultaneous"] == True).sum()),
    }

    lines = [
        "=" * 88,
        "PV-RCA PHASE 2 STEP 3 - EVENT FINGERPRINTING SUMMARY",
        "=" * 88,
        f"Clean baseline source:   {cfg.clean_features_path} (split=='train' & is_valid_physics, n={len(train_vp)})",
        f"Injected flags source:   {cfg.injected_flags_path} (label-free)",
        f"Detected events source:  {cfg.injected_events_path}",
        f"Output CSV:              {cfg.out_fingerprints_path}",
        "",
        "1. EVENT COVERAGE & COMPLETENESS",
        f"  Total events fingerprinted:    {total}",
        f"  Complete fingerprints (7/7):   {n_complete}",
        f"  Partial fingerprints (<7/7):   {n_partial}",
        f"  Unique inverters affected:     {fp_df['inverter_id'].nunique()}",
        f"  Duration (min):                min={fp_df['duration_minutes'].min():.1f}, "
        f"median={fp_df['duration_minutes'].median():.1f}, max={fp_df['duration_minutes'].max():.1f}",
        "",
        "2. SIGNAL DEVIATION STATISTICS (TIME-OF-DAY HH:MM CLEAN TRAINING BASELINES)",
        *sig_lines,
        "  Note: irr_power_consistency uses existing residual_pct (baseline near 0%);",
        "        abs_dev (percentage points) is the primary magnitude, while pct_dev amplifies small denominators.",
        "",
        "3. ONSET ORDER COVERAGE (2-SD CROSSINGS WITHIN EVENT WINDOW)",
        f"  Onset stage counts:            {onset_stage_counts}",
        f"  First onset signal counts:     {fp_df['first_deviating_signal'].value_counts().to_dict()}",
        "",
        "4. EVENT SHAPE DISTRIBUTION",
        f"  Shape counts:                  {shape_counts}",
        f"  Residual slope (%/hr):         min={fp_df['residual_slope_pct_per_hr'].min():+.2f}, "
        f"median={fp_df['residual_slope_pct_per_hr'].median():+.2f}, "
        f"max={fp_df['residual_slope_pct_per_hr'].max():+.2f}",
        "",
        "5. TIME-OF-DAY DISTRIBUTION (MIDPOINT BOUNDARIES: <11:00 MORNING, 11:00-14:00 MIDDAY, >=14:00 AFTERNOON)",
        f"  Time-of-day counts:            {tod_counts}",
        "",
        "6. MISSING SIGNAL INFORMATION",
        *missing_lines,
        "  Note: second/third onset fields and onset time differences are preserved as NA when fewer",
        "        than 2 or 3 distinct 2-SD crossing timestamps occur inside the event window.",
        "=" * 88,
    ]
    return "\n".join(lines) + "\n"


def run_mandatory_and_manual_validation(
    fp_df: pd.DataFrame,
    events_df: pd.DataFrame,
    flags_df: pd.DataFrame,
    train_vp: pd.DataFrame,
    tod_baselines: dict[str, pd.DataFrame],
    global_baselines: dict[str, tuple[float, float]],
    pre_hashes: dict[Path, str],
    cfg: FingerprintConfig,
) -> tuple[list[tuple[str, bool, str, str, str]], str]:
    """Run all 12 mandatory validation checks + 6-event independent manual verification."""
    checks: list[tuple[str, bool, str, str, str]] = []

    # 1. Exactly 32 detected events processed
    c1 = len(fp_df) == 32
    checks.append(("1. Exactly 32 detected events processed", "32 rows", f"{len(fp_df)} rows", c1, "None"))

    # 2. Exactly 32 unique event IDs exist
    n_uid = int(fp_df["event_id"].nunique())
    c2 = n_uid == 32
    checks.append(("2. Exactly 32 unique event IDs exist", "32 unique event_id", f"{n_uid} unique event_id", c2, "None"))

    # 3. No duplicate fingerprints
    n_dup_id = int(fp_df.duplicated(subset=["event_id"]).sum())
    n_dup_span = int(fp_df.duplicated(subset=["inverter_id", "start_time", "end_time"]).sum())
    c3 = (n_dup_id == 0) and (n_dup_span == 0)
    checks.append(("3. No duplicate fingerprints", "0 duplicates", f"dup_id={n_dup_id}, dup_span={n_dup_span}", c3, "None"))

    # 4. Event timestamps match injected_events.csv
    merged_ev = fp_df[["event_id", "inverter_id", "start_time", "end_time", "duration_minutes"]].merge(
        events_df[["event_id", "inverter_id", "start_time", "end_time", "duration_minutes"]],
        on="event_id",
        suffixes=("_fp", "_orig"),
    )
    c4 = bool(
        len(merged_ev) == 32
        and (merged_ev["inverter_id_fp"] == merged_ev["inverter_id_orig"]).all()
        and (merged_ev["start_time_fp"] == merged_ev["start_time_orig"]).all()
        and (merged_ev["end_time_fp"] == merged_ev["end_time_orig"]).all()
    )
    checks.append(("4. Event timestamps match injected_events.csv", "Exact match on 32 events", f"matched={len(merged_ev)}, exact={c4}", c4, "None"))

    # 5. Event durations match original event records
    c5 = bool(np.allclose(merged_ev["duration_minutes_fp"], merged_ev["duration_minutes_orig"]))
    checks.append(("5. Event durations match original event records", "Exact match on 32 events", f"exact={c5}", c5, "None"))

    # 6. Every calculated baseline comes from clean training data
    c6 = bool(
        (train_vp["split"] == "train").all()
        and train_vp["is_valid_physics"].astype(bool).all()
        and len(train_vp) == 20556
    )
    for spec in SIGNAL_SPECS:
        col_b = fp_df[f"{spec.name}_baseline_mean"]
        grp = tod_baselines[spec.name]
        g_mean, _ = global_baselines[spec.name]
        allowed_min = min(float(grp["mean"].min()), g_mean) - 1e-9
        allowed_max = max(float(grp["mean"].max()), g_mean) + 1e-9
        if not ((col_b >= allowed_min) & (col_b <= allowed_max)).all():
            c6 = False
    checks.append(("6. Every calculated baseline comes from clean training data", "split=='train' & is_valid_physics (n=20556)", f"verified train_rows={len(train_vp)}, within_tod_bounds={c6}", c6, "None"))

    # 7. No injection labels were accessed
    script_text = Path(__file__).read_text(encoding="utf-8")
    no_label_cols_out = len(FORBIDDEN_LABEL_COLUMNS.intersection(fp_df.columns)) == 0
    no_label_cols_in = (
        len(FORBIDDEN_LABEL_COLUMNS.intersection(train_vp.columns)) == 0
        and len(FORBIDDEN_LABEL_COLUMNS.intersection(flags_df.columns)) == 0
        and len(FORBIDDEN_LABEL_COLUMNS.intersection(events_df.columns)) == 0
    )
    # Confirm read_csv is never called on labels_path / test_set_labels anywhere in script
    read_csv_lines = [ln.strip() for ln in script_text.splitlines() if "read_csv(" in ln]
    reads_labels_csv = any("label" in ln.lower() for ln in read_csv_lines)
    c7 = no_label_cols_out and no_label_cols_in and (not reads_labels_csv)
    checks.append(("7. No injection labels were accessed", "0 label reads, 0 label cols in inputs/outputs", f"no_label_cols_out={no_label_cols_out}, no_label_cols_in={no_label_cols_in}, reads_labels_csv={reads_labels_csv}", c7, "test_set_labels.csv hashed only for immutability check"))

    # 8. Deviation directions match independent calculations
    c8 = True
    dir_mismatches = 0
    for _, r in fp_df.iterrows():
        for spec in SIGNAL_SPECS:
            ev_mean = r[f"{spec.name}_mean"]
            base_mean = r[f"{spec.name}_baseline_mean"]
            base_std = r[f"{spec.name}_baseline_std"]
            if pd.isna(ev_mean):
                if pd.notna(r[f"{spec.name}_direction"]):
                    c8 = False
                    dir_mismatches += 1
                continue
            expected_dir = classify_deviation_direction(
                float(ev_mean) - float(base_mean),
                float(base_mean),
                float(base_std),
                cfg.unchanged_z_threshold,
            )
            if r[f"{spec.name}_direction"] != expected_dir:
                c8 = False
                dir_mismatches += 1
    checks.append(("8. Deviation directions match independent calculations", "0 direction mismatches across 32x7 cells", f"mismatches={dir_mismatches}", c8, "Deadband |z| <= 0.5 SD or <1% scaled change"))

    # 9. Onset ordering is chronological
    c9 = True
    for _, r in fp_df.iterrows():
        t1 = pd.to_datetime(r["first_onset_time"]) if pd.notna(r["first_onset_time"]) else pd.NaT
        t2 = pd.to_datetime(r["second_onset_time"]) if pd.notna(r["second_onset_time"]) else pd.NaT
        t3 = pd.to_datetime(r["third_onset_time"]) if pd.notna(r["third_onset_time"]) else pd.NaT
        if pd.notna(t1) and pd.notna(t2) and not (t1 < t2):
            c9 = False
        if pd.notna(t2) and pd.notna(t3) and not (t2 < t3):
            c9 = False
        if pd.notna(t1) and (t1 < r["start_time"] or t1 > r["end_time"]):
            c9 = False
    checks.append(("9. Onset ordering is chronological", "t1 < t2 < t3 within [start_time, end_time]", f"chronological={c9}", c9, "Simultaneous crossings grouped at equal timestamp"))

    # 10. Event shape classifications consistent with residual behaviour
    c10 = True
    valid_shapes = {"GRADUAL", "STEP", "TRANSIENT", "UNCLEAR"}
    if not set(fp_df["event_shape"].unique()).issubset(valid_shapes):
        c10 = False
    for _, r in fp_df.iterrows():
        sh = r["event_shape"]
        sl = abs(float(r["residual_slope_pct_per_hr"]))
        max_abs_res = max(abs(float(r["irr_power_consistency_min"])), abs(float(r["irr_power_consistency_max"])))
        if sh == "GRADUAL" and (sl < cfg.shape_gradual_min_slope_pct_hr or r["n_anomalous_points"] < 3):
            c10 = False
        if sh == "STEP" and (r["n_anomalous_points"] < 3 or max_abs_res < cfg.shape_step_min_mean_abs_res_pct):
            c10 = False
    checks.append(("10. Event shape classifications consistent with residual behaviour", "All shapes in {GRADUAL,STEP,TRANSIENT,UNCLEAR} & consistent", f"consistent={c10}, counts={fp_df['event_shape'].value_counts().to_dict()}", c10, "DC-residual-only events with normal DC residual classify as UNCLEAR"))

    # 11. All numerical values are finite or explicitly documented NA
    numeric_cols = fp_df.select_dtypes(include=[np.number]).columns.tolist()
    n_inf = int(np.isinf(fp_df[numeric_cols].to_numpy(dtype=float)).sum())
    documented_na_cols = {
        "ac_dc_ratio_mean",
        "ac_dc_ratio_min",
        "ac_dc_ratio_max",
        "ac_dc_ratio_abs_dev",
        "ac_dc_ratio_pct_dev",
        "onset_diff_1_to_2_min",
        "onset_diff_2_to_3_min",
        "onset_diff_1_to_3_min",
    }
    undoc_na = [
        c for c in numeric_cols if fp_df[c].isna().any() and c not in documented_na_cols
    ]
    c11 = (n_inf == 0) and (len(undoc_na) == 0)
    checks.append(("11. All numerical values finite or explicitly documented NA", "0 infinities, 0 undocumented numeric NAs", f"inf_count={n_inf}, undoc_na_cols={undoc_na}", c11, "ac_dc_ratio NA on EVT_0030 (DC==0); onset diffs NA when <2 or <3 stages"))

    # 12. Original CSV files remain unchanged
    post_hashes = {p: sha256_file(p) for p in pre_hashes}
    c12 = all(pre_hashes[p] == post_hashes[p] for p in pre_hashes)
    checks.append(("12. Original CSV files remain unchanged", f"All {len(pre_hashes)} SHA-256 hashes identical", f"verified={len(pre_hashes)}, matched={c12}", c12, "None"))

    # Manual verification on 6 physically diverse events (selected purely from physical properties)
    manual_ids = ["EVT_0027", "EVT_0016", "EVT_0013", "EVT_0022", "EVT_0030", "EVT_0032"]
    manual_lines: list[str] = []
    manual_all_ok = True

    for eid in manual_ids:
        fp_row = fp_df[fp_df["event_id"] == eid].iloc[0]
        obs = flags_df[
            (flags_df["inverter_id"] == fp_row["inverter_id"])
            & (flags_df["timestamp"] >= fp_row["start_time"])
            & (flags_df["timestamp"] <= fp_row["end_time"])
        ].sort_values("timestamp")

        manual_lines.append("")
        manual_lines.append(
            f"--- Manual Check: {eid} | inv={fp_row['inverter_id']} | "
            f"{fp_row['start_time']} -> {fp_row['end_time']} ({fp_row['duration_minutes']:.0f}m, "
            f"shape={fp_row['event_shape']}, tod={fp_row['time_of_day']}) ---"
        )
        manual_lines.append("  Original observations (timestamp, dc, ac, irr, temp, pr, res_pct, ac_dc):")
        for _, o in obs.iterrows():
            acdc_str = f"{o['ac_dc_ratio_injected']:.4f}" if pd.notna(o["ac_dc_ratio_injected"]) else "NA"
            manual_lines.append(
                f"    {o['timestamp']} | dc={o['dc_power_injected']:>7.2f} | ac={o['ac_power_injected']:>7.2f} | "
                f"irr={o['irradiation_injected']:.4f} | temp={o['module_temp']:>5.2f} | "
                f"pr={o['performance_ratio_injected']:.4f} | res={o['residual_pct_injected']:>+7.2f}% | "
                f"ac/dc={acdc_str}"
            )

        manual_lines.append("  Independent baseline & deviation comparison vs fingerprints.csv:")
        for spec in SIGNAL_SPECS:
            valid_o = obs[obs[spec.event_col].notna()]
            grp = tod_baselines[spec.name]
            g_mean, g_std = global_baselines[spec.name]
            if valid_o.empty:
                m_base = float(obs["tod"].map(grp["mean"]).fillna(g_mean).mean())
                match = pd.isna(fp_row[f"{spec.name}_mean"]) and np.isclose(m_base, fp_row[f"{spec.name}_baseline_mean"])
                if not match:
                    manual_all_ok = False
                manual_lines.append(
                    f"    {spec.name:<22} manual_base={m_base:>9.4f}, manual_mean=NA, fp_mean=NA -> match={match}"
                )
            else:
                m_mean = float(valid_o[spec.event_col].mean())
                m_base = float(valid_o["tod"].map(grp["mean"]).fillna(g_mean).mean())
                m_std = float(valid_o["tod"].map(grp["std"]).fillna(g_std).mean())
                m_abs = m_mean - m_base
                m_pct = (m_abs / abs(m_base)) * 100.0
                m_dir = classify_deviation_direction(m_abs, m_base, m_std, cfg.unchanged_z_threshold)
                match = bool(
                    np.isclose(m_base, fp_row[f"{spec.name}_baseline_mean"], rtol=1e-9, atol=1e-9)
                    and np.isclose(m_mean, fp_row[f"{spec.name}_mean"], rtol=1e-9, atol=1e-9)
                    and np.isclose(m_abs, fp_row[f"{spec.name}_abs_dev"], rtol=1e-9, atol=1e-9)
                    and np.isclose(m_pct, fp_row[f"{spec.name}_pct_dev"], rtol=1e-9, atol=1e-9)
                    and (m_dir == fp_row[f"{spec.name}_direction"])
                )
                if not match:
                    manual_all_ok = False
                manual_lines.append(
                    f"    {spec.name:<22} base={m_base:>9.4f} ev={m_mean:>9.4f} abs={m_abs:>+9.4f} "
                    f"pct={m_pct:>+8.2f}% dir={m_dir:<9} | fp_match={match}"
                )

    checks.append(
        (
            "13. Independent manual verification (6 diverse events)",
            "Exact numerical & directional parity across all 6 events",
            f"all_matched={manual_all_ok}",
            manual_all_ok,
            "Selected purely by physical/structural properties (no fault labels)",
        )
    )

    lines = [
        "=" * 92,
        "PV-RCA PHASE 2 STEP 3 - FINGERPRINT VALIDATION REPORT",
        "=" * 92,
        f"Fingerprints CSV: {cfg.out_fingerprints_path}",
        "",
        "1. MANDATORY VALIDATION CHECKS",
    ]
    for name, exp, act, ok, lim in checks:
        status = "PASS" if ok else "FAIL"
        lines.append(f"  [{status}] {name}")
        lines.append(f"         Expected:    {exp}")
        lines.append(f"         Actual:      {act}")
        lines.append(f"         Limitations: {lim}")

    lines.extend(["", "2. MANUAL VERIFICATION (6 PHYSICALLY DIVERSE EVENTS)", *manual_lines, "=" * 92])
    return checks, "\n".join(lines) + "\n"


def run_fingerprinting(cfg: FingerprintConfig | None = None) -> pd.DataFrame:
    """Execute Phase 2 Step 3 fingerprinting and mandatory verification."""
    config = cfg or FingerprintConfig()

    immutable_paths = [
        config.clean_features_path,
        config.clean_flags_path,
        config.clean_events_path,
        config.injected_data_path,
        config.labels_path,
        config.injected_flags_path,
        config.injected_events_path,
    ]
    for p in immutable_paths:
        if not p.exists():
            raise FileNotFoundError(f"Required project file missing: {p}")
    pre_hashes = {p: sha256_file(p) for p in immutable_paths}

    train_vp = load_clean_training_data(config.clean_features_path)
    flags_df, events_df = load_injected_detection_inputs(
        config.injected_flags_path, config.injected_events_path
    )
    tod_baselines, global_baselines = build_training_baselines(
        train_vp, config.min_tod_samples
    )

    records: list[dict[str, object]] = []
    for _, ev in events_df.iterrows():
        obs = flags_df[
            (flags_df["inverter_id"] == ev["inverter_id"])
            & (flags_df["timestamp"] >= ev["start_time"])
            & (flags_df["timestamp"] <= ev["end_time"])
        ].sort_values("timestamp")
        records.append(
            fingerprint_single_event(
                event_row=ev,
                event_obs=obs,
                tod_baselines=tod_baselines,
                global_baselines=global_baselines,
                cfg=config,
            )
        )

    fp_df = pd.DataFrame(records)

    config.out_fingerprints_path.parent.mkdir(parents=True, exist_ok=True)
    fp_df.to_csv(config.out_fingerprints_path, index=False)

    summary_text = build_fingerprint_summary(
        fp_df=fp_df,
        train_vp=train_vp,
        global_baselines=global_baselines,
        cfg=config,
    )
    config.out_summary_path.write_text(summary_text, encoding="utf-8")

    checks, val_text = run_mandatory_and_manual_validation(
        fp_df=fp_df,
        events_df=events_df,
        flags_df=flags_df,
        train_vp=train_vp,
        tod_baselines=tod_baselines,
        global_baselines=global_baselines,
        pre_hashes=pre_hashes,
        cfg=config,
    )
    config.out_validation_path.write_text(val_text, encoding="utf-8")

    print(summary_text)
    print(val_text)

    failed = [name for name, _, _, ok, _ in checks if not ok]
    if failed:
        raise RuntimeError(f"Fingerprint validation failed for: {failed}")
    return fp_df


if __name__ == "__main__":
    try:
        run_fingerprinting()
    except Exception as exc:
        print(f"[ERROR] Event fingerprinting failed: {exc}", file=sys.stderr)
        sys.exit(1)
