"""Phase 1 - Step 4: Multi-Detector Anomaly Detection and Event Grouping.

Reads data/clean/features.csv and fits four complementary anomaly detectors
exclusively on the chronological training split (2020-05-15 to 2020-06-03), then
applies learned models/thresholds to the test split (2020-06-04 to 2020-06-17):
  1. Physics residual detector (|residual_pct| > train_mean + 3 * train_std)
  2. Group benchmark detector (100 W/m2 x 5 C median dc_power_scaled, 3-sigma)
  3. Isolation Forest (contamination=0.02, fixed seed)
  4. MLPRegressor bottleneck autoencoder (99th percentile train MSE)

Combines flags via 2-out-of-4 consensus, groups consecutive inverter anomalies
into events (>= 30 minutes, bridging at most one 15-minute gap), and writes:
  - data/clean/detector_flags.csv
  - data/clean/events.csv
  - report/detection_summary.txt
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


MODEL_FEATURES = [
    "irradiation",
    "module_temp",
    "dc_power_scaled",
    "ac_power",
    "performance_ratio",
    "dc_ramp_rate_per_hr",
]


@dataclass(frozen=True)
class DetectionConfig:
    """Configurable paths, seeds, and detector hyperparameters."""

    project_root: Path = Path(__file__).resolve().parent.parent
    random_seed: int = 42

    # Detector 1: Physics residual
    physics_sigma_mult: float = 3.0

    # Detector 2: Group benchmark (100 W/m2 x 5 C)
    irr_bin_width_wm2: float = 100.0
    temp_bin_width_c: float = 5.0
    min_group_train_samples: int = 20
    group_sigma_mult: float = 3.0

    # Detector 3: Isolation Forest
    iforest_contamination: float = 0.02
    iforest_n_estimators: int = 200

    # Detector 4: MLP Autoencoder
    ae_hidden_layers: tuple[int, ...] = (16, 3, 16)
    ae_max_iter: int = 300
    ae_quantile: float = 0.99

    # Consensus & Event grouping
    consensus_min_votes: int = 2
    step_minutes: float = 15.0
    max_event_gap_minutes: float = 30.0
    min_event_duration_minutes: float = 30.0

    @property
    def input_features_path(self) -> Path:
        return self.project_root / "data" / "clean" / "features.csv"

    @property
    def output_flags_path(self) -> Path:
        return self.project_root / "data" / "clean" / "detector_flags.csv"

    @property
    def output_events_path(self) -> Path:
        return self.project_root / "data" / "clean" / "events.csv"

    @property
    def summary_path(self) -> Path:
        return self.project_root / "report" / "detection_summary.txt"


def load_features(path: Path) -> pd.DataFrame:
    """Load feature-engineered dataset and validate required columns."""
    if not path.exists():
        raise FileNotFoundError(f"Features file not found: {path}")
    df = pd.read_csv(path, parse_dates=["timestamp"])
    required = {
        "timestamp",
        "inverter_id",
        "split",
        "is_valid_physics",
        "residual_pct",
        "power_loss",
        "dt_minutes",
        *MODEL_FEATURES,
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path.name}: {sorted(missing)}")

    df["is_valid_physics"] = df["is_valid_physics"].astype(bool)
    df = df.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True)
    return df


def run_physics_residual_detector(
    df: pd.DataFrame, valid_mask: pd.Series, train_mask: pd.Series, sigma_mult: float
) -> tuple[pd.Series, dict[str, float]]:
    """Detector 1: Flag |residual_pct| > train_mean + 3 * train_std on valid physics rows."""
    fit_mask = valid_mask & train_mask & df["residual_pct"].notna()
    abs_train = df.loc[fit_mask, "residual_pct"].abs()
    if abs_train.empty:
        raise ValueError("No valid training rows for physics residual detector.")

    mean_abs = float(abs_train.mean())
    std_abs = float(abs_train.std(ddof=1))
    threshold = mean_abs + sigma_mult * std_abs

    flags = pd.Series(pd.NA, index=df.index, dtype="boolean")
    eval_mask = valid_mask & df["residual_pct"].notna()
    flags.loc[eval_mask] = (df.loc[eval_mask, "residual_pct"].abs() > threshold).astype(
        "boolean"
    )

    info = {
        "train_mean_abs_residual_pct": mean_abs,
        "train_std_abs_residual_pct": std_abs,
        "threshold_abs_residual_pct": threshold,
    }
    return flags, info


def run_group_benchmark_detector(
    df: pd.DataFrame,
    valid_mask: pd.Series,
    train_mask: pd.Series,
    cfg: DetectionConfig,
) -> tuple[pd.Series, pd.Series, dict[str, float | int]]:
    """Detector 2: Compare dc_power_scaled against 100 W/m2 x 5 C training medians."""
    irr_wm2 = df["irradiation"] * 1000.0
    irr_bin = np.floor(irr_wm2 / cfg.irr_bin_width_wm2) * cfg.irr_bin_width_wm2
    temp_bin = np.floor(df["module_temp"] / cfg.temp_bin_width_c) * cfg.temp_bin_width_c

    work = pd.DataFrame(
        {
            "irr_bin": irr_bin,
            "temp_bin": temp_bin,
            "dc_power_scaled": df["dc_power_scaled"],
        },
        index=df.index,
    )

    fit_mask = valid_mask & train_mask & work["irr_bin"].notna() & work["temp_bin"].notna()
    train_groups = (
        work.loc[fit_mask]
        .groupby(["irr_bin", "temp_bin"], as_index=False)
        .agg(
            group_count=("dc_power_scaled", "count"),
            group_median_dc=("dc_power_scaled", "median"),
        )
    )
    sufficient_groups = train_groups[
        train_groups["group_count"] >= cfg.min_group_train_samples
    ].copy()
    insufficient_train_bins = int(len(train_groups) - len(sufficient_groups))

    mapped = work.merge(
        sufficient_groups[["irr_bin", "temp_bin", "group_median_dc"]],
        on=["irr_bin", "temp_bin"],
        how="left",
    )
    mapped.index = df.index
    group_median = mapped["group_median_dc"]

    eval_mask = valid_mask & group_median.notna() & df["dc_power_scaled"].notna()
    train_eval_mask = eval_mask & train_mask

    train_dev = df.loc[train_eval_mask, "dc_power_scaled"] - group_median.loc[train_eval_mask]
    if train_dev.empty:
        raise ValueError("No valid training observations matched sufficient benchmark groups.")

    dev_std = float(train_dev.std(ddof=1))
    threshold = cfg.group_sigma_mult * dev_std

    flags = pd.Series(pd.NA, index=df.index, dtype="boolean")
    all_dev = df.loc[eval_mask, "dc_power_scaled"] - group_median.loc[eval_mask]
    flags.loc[eval_mask] = (all_dev.abs() > threshold).astype("boolean")

    info = {
        "total_train_bins": int(len(train_groups)),
        "sufficient_train_bins": int(len(sufficient_groups)),
        "insufficient_train_bins": insufficient_train_bins,
        "min_group_train_samples": cfg.min_group_train_samples,
        "train_dev_std": dev_std,
        "threshold_abs_dev_dc": threshold,
        "missing_eval_valid_physics": int((valid_mask & flags.isna()).sum()),
    }
    return flags, group_median, info


def run_iforest_detector(
    df: pd.DataFrame,
    valid_mask: pd.Series,
    train_mask: pd.Series,
    cfg: DetectionConfig,
) -> tuple[pd.Series, dict[str, float | int]]:
    """Detector 3: Isolation Forest fitted on valid daytime training features."""
    fit_mask = valid_mask & train_mask
    X_train = df.loc[fit_mask, MODEL_FEATURES]
    X_eval = df.loc[valid_mask, MODEL_FEATURES]

    if X_train.empty:
        raise ValueError("No valid training rows for Isolation Forest detector.")

    pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "iforest",
                IsolationForest(
                    contamination=cfg.iforest_contamination,
                    n_estimators=cfg.iforest_n_estimators,
                    random_state=cfg.random_seed,
                ),
            ),
        ]
    )
    pipe.fit(X_train)

    preds = pipe.predict(X_eval)  # -1 = anomaly, 1 = normal
    scores = pipe.decision_function(X_eval)

    flags = pd.Series(pd.NA, index=df.index, dtype="boolean")
    flags.loc[valid_mask] = pd.Series(preds == -1, index=X_eval.index, dtype="boolean")

    info = {
        "contamination": cfg.iforest_contamination,
        "train_imputed_ramp_nans": int(X_train["dc_ramp_rate_per_hr"].isna().sum()),
        "eval_imputed_ramp_nans": int(X_eval["dc_ramp_rate_per_hr"].isna().sum()),
        "min_decision_score": float(np.min(scores)),
        "train_flagged": int((flags.loc[fit_mask] == True).sum()),
    }
    return flags, info


def run_autoencoder_detector(
    df: pd.DataFrame,
    valid_mask: pd.Series,
    train_mask: pd.Series,
    cfg: DetectionConfig,
) -> tuple[pd.Series, pd.Series, dict[str, float | int]]:
    """Detector 4: MLPRegressor bottleneck autoencoder with 99th-pct train MSE threshold."""
    fit_mask = valid_mask & train_mask
    X_train_raw = df.loc[fit_mask, MODEL_FEATURES]
    X_eval_raw = df.loc[valid_mask, MODEL_FEATURES]

    if X_train_raw.empty:
        raise ValueError("No valid training rows for autoencoder detector.")

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(imputer.fit_transform(X_train_raw))
    X_eval_scaled = scaler.transform(imputer.transform(X_eval_raw))

    ae = MLPRegressor(
        hidden_layer_sizes=cfg.ae_hidden_layers,
        activation="relu",
        max_iter=cfg.ae_max_iter,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=cfg.random_seed,
    )
    ae.fit(X_train_scaled, X_train_scaled)

    train_recon = ae.predict(X_train_scaled)
    train_mse = np.mean((X_train_scaled - train_recon) ** 2, axis=1)
    threshold = float(np.quantile(train_mse, cfg.ae_quantile))

    eval_recon = ae.predict(X_eval_scaled)
    eval_mse = np.mean((X_eval_scaled - eval_recon) ** 2, axis=1)

    recon_series = pd.Series(np.nan, index=df.index, dtype=float)
    recon_series.loc[valid_mask] = eval_mse

    flags = pd.Series(pd.NA, index=df.index, dtype="boolean")
    flags.loc[valid_mask] = pd.Series(
        eval_mse > threshold, index=X_eval_raw.index, dtype="boolean"
    )

    info = {
        "architecture": str(cfg.ae_hidden_layers),
        "n_iter": int(ae.n_iter_),
        "train_mse_quantile": cfg.ae_quantile,
        "threshold_mse": threshold,
        "train_mse_median": float(np.median(train_mse)),
        "eval_mse_max": float(np.max(eval_mse)),
    }
    return flags, recon_series, info


def compute_consensus(
    df: pd.DataFrame,
    physics_flag: pd.Series,
    group_flag: pd.Series,
    iforest_flag: pd.Series,
    autoencoder_flag: pd.Series,
    min_votes: int,
) -> pd.DataFrame:
    """Combine the four detector outputs with explicit missing-output tracking."""
    out = df.copy()
    out["physics_flag"] = physics_flag
    out["group_flag"] = group_flag
    out["iforest_flag"] = iforest_flag
    out["autoencoder_flag"] = autoencoder_flag

    flag_cols = ["physics_flag", "group_flag", "iforest_flag", "autoencoder_flag"]
    flag_frame = out[flag_cols]

    out["n_detectors_valid"] = flag_frame.notna().sum(axis=1).astype(int)
    out["n_detectors_missing"] = flag_frame.isna().sum(axis=1).astype(int)

    # Count True votes across available (non-missing) detectors
    votes = flag_frame.fillna(False).astype(int).sum(axis=1)
    out["anomaly_votes"] = votes.astype(int)
    out["is_anomaly"] = (out["anomaly_votes"] >= min_votes).astype(bool)
    return out


def group_anomaly_events(flags_df: pd.DataFrame, cfg: DetectionConfig) -> pd.DataFrame:
    """Group consecutive anomalous inverter observations into events >= 30 minutes."""
    anom = flags_df[flags_df["is_anomaly"]].sort_values(
        ["inverter_id", "timestamp"]
    ).copy()

    columns = [
        "event_id",
        "inverter_id",
        "split",
        "start_time",
        "end_time",
        "duration_minutes",
        "n_anomalous_points",
        "mean_residual_pct",
        "minimum_residual_pct",
        "total_energy_loss_kwh",
    ]
    if anom.empty:
        return pd.DataFrame(columns=columns)

    events: list[dict[str, object]] = []
    event_counter = 1

    for inverter_id, inv_df in anom.groupby("inverter_id", sort=True):
        inv_df = inv_df.sort_values("timestamp").reset_index(drop=True)
        gap_minutes = inv_df["timestamp"].diff().dt.total_seconds() / 60.0
        # Bridge at most one missing 15-minute slot (gap <= 30 min)
        new_event = gap_minutes.isna() | (gap_minutes > cfg.max_event_gap_minutes)
        inv_df["local_event"] = new_event.cumsum()

        for _, ev in inv_df.groupby("local_event", sort=True):
            start_time = ev["timestamp"].iloc[0]
            end_time = ev["timestamp"].iloc[-1]
            # Each 15-min observation represents a 15-min window [t, t + 15m)
            duration_minutes = float(
                (end_time - start_time).total_seconds() / 60.0 + cfg.step_minutes
            )
            if duration_minutes < cfg.min_event_duration_minutes:
                continue

            # Energy loss only across valid consecutive 15-minute intervals
            valid_energy_mask = (ev["dt_minutes"] == cfg.step_minutes) & ev[
                "power_loss"
            ].notna()
            energy_loss = float(
                (ev.loc[valid_energy_mask, "power_loss"] * (cfg.step_minutes / 60.0)).sum()
            )

            splits_present = sorted(ev["split"].unique().tolist())
            event_split = splits_present[0] if len(splits_present) == 1 else "mixed"

            events.append(
                {
                    "event_id": f"EVT_{event_counter:04d}",
                    "inverter_id": inverter_id,
                    "split": event_split,
                    "start_time": start_time,
                    "end_time": end_time,
                    "duration_minutes": duration_minutes,
                    "n_anomalous_points": int(len(ev)),
                    "mean_residual_pct": float(ev["residual_pct"].mean()),
                    "minimum_residual_pct": float(ev["residual_pct"].min()),
                    "total_energy_loss_kwh": energy_loss,
                }
            )
            event_counter += 1

    events_df = pd.DataFrame(events, columns=columns)
    if not events_df.empty:
        events_df = events_df.sort_values(
            ["start_time", "inverter_id"]
        ).reset_index(drop=True)
        events_df["event_id"] = [f"EVT_{i:04d}" for i in range(1, len(events_df) + 1)]
    return events_df


def build_detection_summary(
    flags_df: pd.DataFrame,
    events_df: pd.DataFrame,
    d1_info: dict,
    d2_info: dict,
    d3_info: dict,
    d4_info: dict,
    cfg: DetectionConfig,
) -> str:
    """Format comprehensive detection and event-grouping validation report."""
    train_df = flags_df[flags_df["split"] == "train"]
    test_df = flags_df[flags_df["split"] == "test"]
    vp_df = flags_df[flags_df["is_valid_physics"]]

    flag_cols = ["physics_flag", "group_flag", "iforest_flag", "autoencoder_flag"]
    detector_lines = []
    for col in flag_cols:
        total_flagged = int((flags_df[col] == True).sum())
        train_flagged = int((train_df[col] == True).sum())
        test_flagged = int((test_df[col] == True).sum())
        missing_all = int(flags_df[col].isna().sum())
        missing_vp = int(vp_df[col].isna().sum())
        detector_lines.append(
            f"  {col:<18} total={total_flagged:>5d} (train={train_flagged:>4d}, test={test_flagged:>4d}) | "
            f"missing_all={missing_all:>5d}, missing_valid_physics={missing_vp:>4d}"
        )

    ev_per_inv = (
        events_df.groupby("inverter_id").size().to_dict()
        if not events_df.empty
        else {}
    )
    ev_by_split = (
        events_df["split"].value_counts().to_dict() if not events_df.empty else {}
    )

    lines = [
        "=" * 82,
        "PV-RCA PHASE 1 STEP 4 - ANOMALY DETECTION & EVENT GROUPING SUMMARY",
        "=" * 82,
        f"Input features:      {cfg.input_features_path}",
        f"Random seed:         {cfg.random_seed}",
        f"Total rows:          {len(flags_df)} (train={len(train_df)}, test={len(test_df)})",
        f"Valid physics rows:  {len(vp_df)} (train={int((train_df['is_valid_physics']).sum())}, "
        f"test={int((test_df['is_valid_physics']).sum())})",
        f"Non-valid-physics:   {int((~flags_df['is_valid_physics']).sum())} rows (detectors output NA)",
        "",
        "1. LEARNED TRAINING THRESHOLDS & MODEL PARAMETERS",
        "  [Detector 1 - Physics Residual]",
        f"    Train |residual_pct| mean: {d1_info['train_mean_abs_residual_pct']:.4f}%, "
        f"std: {d1_info['train_std_abs_residual_pct']:.4f}%",
        f"    Threshold (mean + 3*std):  {d1_info['threshold_abs_residual_pct']:.4f}%",
        "  [Detector 2 - Group Benchmark (100 W/m2 x 5 C)]",
        f"    Train bins total={d2_info['total_train_bins']}, "
        f"sufficient (>={d2_info['min_group_train_samples']})={d2_info['sufficient_train_bins']}, "
        f"insufficient={d2_info['insufficient_train_bins']}",
        f"    Train dev std: {d2_info['train_dev_std']:.4f}, "
        f"Threshold (3*std): {d2_info['threshold_abs_dev_dc']:.4f}",
        f"    Valid-physics rows missing group benchmark (unseen/insufficient bin): "
        f"{d2_info['missing_eval_valid_physics']}",
        "  [Detector 3 - Isolation Forest]",
        f"    Features: {MODEL_FEATURES}",
        f"    contamination={d3_info['contamination']}, n_estimators={cfg.iforest_n_estimators}",
        f"    Imputed dc_ramp_rate_per_hr NaNs (train/all valid_physics): "
        f"{d3_info['train_imputed_ramp_nans']} / {d3_info['eval_imputed_ramp_nans']}",
        "  [Detector 4 - MLPRegressor Autoencoder]",
        f"    Architecture={d4_info['architecture']}, n_iter={d4_info['n_iter']}",
        f"    Train MSE median={d4_info['train_mse_median']:.6f}, "
        f"Threshold ({int(d4_info['train_mse_quantile']*100)}th pct)={d4_info['threshold_mse']:.6f}",
        "",
        "2. DETECTOR FLAGS & MISSING OUTPUTS",
        *detector_lines,
        "",
        "3. CONSENSUS ANOMALIES (>= 2 OF 4 DETECTORS)",
        f"  Total consensus anomalies: {int(flags_df['is_anomaly'].sum())} / {len(flags_df)} "
        f"({100.0 * flags_df['is_anomaly'].sum() / len(vp_df):.2f}% of valid physics rows)",
        f"  Train consensus anomalies: {int(train_df['is_anomaly'].sum())} / {int(train_df['is_valid_physics'].sum())} valid physics",
        f"  Test consensus anomalies:  {int(test_df['is_anomaly'].sum())} / {int(test_df['is_valid_physics'].sum())} valid physics",
        f"  Vote count distribution:   {flags_df['anomaly_votes'].value_counts().sort_index().to_dict()}",
        f"  Valid-physics rows with partial missing detectors (n_detectors_valid < 4): "
        f"{int((vp_df['n_detectors_valid'] < 4).sum())}",
        "",
        "4. GROUPED ANOMALY EVENTS (>= 30 MIN, MAX GAP 1 MISSING 15-MIN STEP)",
        f"  Total events:     {len(events_df)}",
        f"  Events by split:  {ev_by_split}",
        f"  Unique inverters with events: {len(ev_per_inv)} / {flags_df['inverter_id'].nunique()}",
        f"  Events per inverter: {ev_per_inv}",
        *(
            [
                f"  Duration (min):   min={events_df['duration_minutes'].min():.1f}, "
                f"median={events_df['duration_minutes'].median():.1f}, "
                f"max={events_df['duration_minutes'].max():.1f}",
                f"  Energy loss sum:  {events_df['total_energy_loss_kwh'].sum():.2f} "
                f"(mean_res_pct median={events_df['mean_residual_pct'].median():.2f}%)",
            ]
            if not events_df.empty
            else ["  No events met the >= 30 minute duration criterion."]
        ),
        "",
        "5. LIMITATIONS & WARNINGS",
        "  - Nighttime / missing-weather rows (~is_valid_physics) are not evaluated by detectors "
        "and retain NA detector flags rather than being treated as confirmed normal daytime points.",
        "  - Detector 2 leaves group_flag as NA on unseen or insufficient-sample (irr, temp) bins "
        "rather than inventing benchmark medians; those rows are tracked via n_detectors_valid.",
        "  - Training data is unlabelled, so thresholds learn from real baseline operations that may "
        "include minor historical anomalies.",
        "  - total_energy_loss_kwh computes power_loss * 0.25 on valid 15-minute steps using "
        "dc_power_scaled units (reported as kWh-equivalent per Plant 1 yield scale).",
        "=" * 82,
    ]
    return "\n".join(lines) + "\n"


def run_detection(cfg: DetectionConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute Phase 1 Step 4 anomaly detection and event grouping."""
    config = cfg or DetectionConfig()
    np.random.seed(config.random_seed)

    df = load_features(config.input_features_path)
    valid_mask = df["is_valid_physics"].astype(bool)
    train_mask = df["split"] == "train"

    physics_flag, d1_info = run_physics_residual_detector(
        df, valid_mask, train_mask, config.physics_sigma_mult
    )
    group_flag, group_median, d2_info = run_group_benchmark_detector(
        df, valid_mask, train_mask, config
    )
    iforest_flag, d3_info = run_iforest_detector(
        df, valid_mask, train_mask, config
    )
    autoencoder_flag, ae_mse, d4_info = run_autoencoder_detector(
        df, valid_mask, train_mask, config
    )

    flags_df = compute_consensus(
        df=df,
        physics_flag=physics_flag,
        group_flag=group_flag,
        iforest_flag=iforest_flag,
        autoencoder_flag=autoencoder_flag,
        min_votes=config.consensus_min_votes,
    )
    flags_df["group_benchmark_dc"] = group_median
    flags_df["autoencoder_mse"] = ae_mse

    events_df = group_anomaly_events(flags_df, config)

    config.output_flags_path.parent.mkdir(parents=True, exist_ok=True)
    config.summary_path.parent.mkdir(parents=True, exist_ok=True)

    flags_df.to_csv(config.output_flags_path, index=False)
    events_df.to_csv(config.output_events_path, index=False)

    summary_text = build_detection_summary(
        flags_df=flags_df,
        events_df=events_df,
        d1_info=d1_info,
        d2_info=d2_info,
        d3_info=d3_info,
        d4_info=d4_info,
        cfg=config,
    )
    config.summary_path.write_text(summary_text, encoding="utf-8")
    print(summary_text)
    return flags_df, events_df


if __name__ == "__main__":
    try:
        run_detection()
    except Exception as exc:
        print(f"[ERROR] Anomaly detection failed: {exc}", file=sys.stderr)
        sys.exit(1)
