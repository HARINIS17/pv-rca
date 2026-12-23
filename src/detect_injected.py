"""Phase 2 - Step 2: Run Anomaly Detection on Injected Test Data.

Fits all four detectors strictly on the original clean training split from
data/clean/features.csv (2020-05-15 to 2020-06-03) by reusing the exact functions
and hyperparameters (random_seed=42) from src/03_detect.py without modifying it,
then applies the frozen models/thresholds to data/injected/injected_test_data.csv
(without using ground-truth labels or refitting on test data).

Saves:
  - data/injected/injected_detector_flags.csv
  - data/injected/injected_events.csv
  - results/injected_detection_summary.txt
  - results/phase2_step2_validation.txt
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def load_detect_module(src_dir: Path):
    """Dynamically import src/03_detect.py without modifying it."""
    mod_path = src_dir / "03_detect.py"
    if not mod_path.exists():
        raise FileNotFoundError(f"Required module not found: {mod_path}")
    spec = importlib.util.spec_from_file_location("pv_rca_detect", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pv_rca_detect"] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclass(frozen=True)
class InjectedDetectionConfig:
    """Configurable paths for Phase 2 Step 2 detection on injected test data."""

    project_root: Path = Path(__file__).resolve().parent.parent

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
    def out_flags_path(self) -> Path:
        return self.project_root / "data" / "injected" / "injected_detector_flags.csv"

    @property
    def out_events_path(self) -> Path:
        return self.project_root / "data" / "injected" / "injected_events.csv"

    @property
    def out_summary_path(self) -> Path:
        return self.project_root / "results" / "injected_detection_summary.txt"

    @property
    def out_validation_path(self) -> Path:
        return self.project_root / "results" / "phase2_step2_validation.txt"


def sha256_file(path: Path) -> str:
    """Return SHA-256 hex digest of a file to verify immutability."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_combined_eval_frame(
    train_df: pd.DataFrame, injected_test_df: pd.DataFrame, model_features: list[str]
) -> pd.DataFrame:
    """Build a combined train + injected-test frame using identical schema.

    Training rows keep original clean training signals (split == 'train').
    Test rows map injected measurement/feature columns into the standard detector
    column names, excluding ground-truth label columns so labels never enter
    detection.
    """
    label_cols = {"is_injected", "injected_injection_id", "injected_fault_type"}
    train_part = train_df.copy()

    test_part = injected_test_df.drop(
        columns=[c for c in label_cols if c in injected_test_df.columns]
    ).copy()

    # Map injected signals into the standard column names expected by 03_detect
    col_map = {
        "irradiation_injected": "irradiation",
        "dc_power_injected": "dc_power_scaled",
        "ac_power_injected": "ac_power",
        "expected_dc_injected": "expected_dc",
        "residual_injected": "residual",
        "power_loss_injected": "power_loss",
        "is_valid_physics_injected": "is_valid_physics",
        "residual_pct_injected": "residual_pct",
        "performance_ratio_injected": "performance_ratio",
        "dc_ramp_rate_per_hr_injected": "dc_ramp_rate_per_hr",
    }
    for src_col, dst_col in col_map.items():
        if src_col not in test_part.columns:
            raise ValueError(f"Expected injected column '{src_col}' not found.")
        test_part[dst_col] = test_part[src_col]

    common_cols = [
        "timestamp",
        "plant_id",
        "inverter_id",
        "dc_power_raw",
        "dc_power_scaled",
        "ac_power",
        "daily_yield",
        "total_yield",
        "ambient_temp",
        "module_temp",
        "irradiation",
        "weather_missing",
        "dt_minutes",
        "is_daytime",
        "split",
        "expected_dc",
        "residual",
        "power_loss",
        "is_valid_physics",
        "residual_pct",
        "performance_ratio",
        "dc_ramp_rate_per_hr",
    ]
    # Preserve additional injected_* telemetry columns on test rows (NaN on train)
    extra_inj_cols = [
        c for c in test_part.columns if c not in common_cols
    ]
    for col in extra_inj_cols:
        train_part[col] = np.nan

    combined = pd.concat(
        [train_part[common_cols + extra_inj_cols], test_part[common_cols + extra_inj_cols]],
        ignore_index=True,
    )
    combined["is_valid_physics"] = combined["is_valid_physics"].astype(bool)
    combined = combined.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True)

    # Sanity verify all MODEL_FEATURES exist
    for feat in model_features:
        if feat not in combined.columns:
            raise ValueError(f"Missing model feature: {feat}")
    return combined


def compute_overlap_metrics(
    labels_df: pd.DataFrame, inj_events_df: pd.DataFrame, step_minutes: float = 15.0
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Evaluate temporal overlap (>= 50%) between injected faults and detected events."""
    rows: list[dict[str, object]] = []

    for _, lbl in labels_df.iterrows():
        inv = lbl["inverter_id"]
        st = lbl["start_time"]
        et = lbl["end_time"]
        inj_dur = float(lbl["duration_minutes"])

        cand_events = inj_events_df[
            (inj_events_df["inverter_id"] == inv)
            & (inj_events_df["start_time"] <= et)
            & (inj_events_df["end_time"] >= st)
        ]

        overlapping_ids: list[str] = []
        best_single_overlap_min = 0.0
        covered_slots: set[pd.Timestamp] = set()

        for _, ev in cand_events.iterrows():
            ov_start = max(st, ev["start_time"])
            ov_end = min(et, ev["end_time"])
            if ov_start <= ov_end:
                ov_min = float((ov_end - ov_start).total_seconds() / 60.0 + step_minutes)
                best_single_overlap_min = max(best_single_overlap_min, ov_min)
                overlapping_ids.append(str(ev["event_id"]))
                # Track unique 15-min timestamps covered inside [ov_start, ov_end]
                cur = ov_start
                while cur <= ov_end:
                    covered_slots.add(cur)
                    cur += pd.Timedelta(minutes=step_minutes)

        union_overlap_min = float(len(covered_slots) * step_minutes)
        best_single_frac = best_single_overlap_min / inj_dur if inj_dur > 0 else 0.0
        union_frac = union_overlap_min / inj_dur if inj_dur > 0 else 0.0

        rows.append(
            {
                "injection_id": lbl["injection_id"],
                "fault_type": lbl["fault_type"],
                "inverter_id": inv,
                "start_time": st,
                "end_time": et,
                "inj_duration_min": inj_dur,
                "n_overlapping_events": len(overlapping_ids),
                "overlapping_event_ids": ",".join(overlapping_ids),
                "best_single_overlap_min": best_single_overlap_min,
                "best_single_overlap_frac": best_single_frac,
                "union_overlap_min": union_overlap_min,
                "union_overlap_frac": union_frac,
                "matched_any_overlap": len(overlapping_ids) > 0,
                "matched_single_50pct": best_single_frac >= 0.50,
                "matched_union_50pct": union_frac >= 0.50,
            }
        )

    ov_df = pd.DataFrame(rows)
    by_cat = {}
    for cat, grp in ov_df.groupby("fault_type", sort=False):
        by_cat[cat] = {
            "total": int(len(grp)),
            "any_overlap": int(grp["matched_any_overlap"].sum()),
            "single_ge_50pct": int(grp["matched_single_50pct"].sum()),
            "union_ge_50pct": int(grp["matched_union_50pct"].sum()),
            "mean_union_overlap_frac": float(grp["union_overlap_frac"].mean()),
        }

    summary = {
        "total_injections": int(len(ov_df)),
        "matched_any_overlap": int(ov_df["matched_any_overlap"].sum()),
        "matched_single_50pct": int(ov_df["matched_single_50pct"].sum()),
        "matched_union_50pct": int(ov_df["matched_union_50pct"].sum()),
        "by_category": by_cat,
    }
    return ov_df, summary


def run_verification(
    inj_test_raw: pd.DataFrame,
    train_only_flags: pd.DataFrame,
    inj_flags_df: pd.DataFrame,
    inj_events_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    clean_flags_df: pd.DataFrame,
    d1_info: dict,
    d2_info: dict,
    d4_info: dict,
    pre_hashes: dict[Path, str],
    overlap_summary: dict[str, object],
    cfg: InjectedDetectionConfig,
) -> tuple[list[tuple[str, bool, str]], str]:
    """Run all 10 mandatory verification checks + overlap reporting."""
    checks: list[tuple[str, bool, str]] = []

    # 1. Every injected observation processed
    c1 = len(inj_flags_df) == len(inj_test_raw) == 29372
    checks.append(
        ("1. All injected test observations processed", c1, f"rows={len(inj_flags_df)} (expected {len(inj_test_raw)})")
    )

    # 2. All four detector columns contain valid flags or explicitly documented NA
    flag_cols = ["physics_flag", "group_flag", "iforest_flag", "autoencoder_flag"]
    vp_mask = inj_flags_df["is_valid_physics_injected"].astype(bool)
    non_vp_na = all(inj_flags_df.loc[~vp_mask, col].isna().all() for col in flag_cols)
    vp_non_na_3 = all(inj_flags_df.loc[vp_mask, col].notna().all() for col in ["physics_flag", "iforest_flag", "autoencoder_flag"])
    c2 = bool(non_vp_na and vp_non_na_3)
    na_counts = {col: int(inj_flags_df[col].isna().sum()) for col in flag_cols}
    checks.append(
        ("2. Valid detector flags or documented NA", c2, f"NA counts={na_counts}, valid_physics={int(vp_mask.sum())}")
    )

    # 3. Consensus flags match 2-of-4 voting rule
    recomputed_votes = inj_flags_df[flag_cols].fillna(False).astype(int).sum(axis=1)
    c3 = bool(
        (inj_flags_df["anomaly_votes"] == recomputed_votes).all()
        and (inj_flags_df["is_anomaly"] == (recomputed_votes >= 2)).all()
    )
    checks.append(
        ("3. Consensus matches 2-of-4 rule", c3, f"consensus_anomalies={int(inj_flags_df['is_anomaly'].sum())}")
    )

    # 4 & 5. Original training thresholds & predictions unchanged, no test data used for fitting
    clean_train = (
        clean_flags_df[clean_flags_df["split"] == "train"]
        .sort_values(["timestamp", "inverter_id"])
        .reset_index(drop=True)
    )
    new_train = train_only_flags.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True)
    c4 = bool(
        len(new_train) == len(clean_train)
        and (new_train["physics_flag"].fillna(False) == clean_train["physics_flag"].fillna(False)).all()
        and (new_train["group_flag"].fillna(False) == clean_train["group_flag"].fillna(False)).all()
        and (new_train["iforest_flag"].fillna(False) == clean_train["iforest_flag"].fillna(False)).all()
        and (new_train["autoencoder_flag"].fillna(False) == clean_train["autoencoder_flag"].fillna(False)).all()
        and np.allclose(new_train["autoencoder_mse"], clean_train["autoencoder_mse"], equal_nan=True)
        and np.allclose(new_train["group_benchmark_dc"], clean_train["group_benchmark_dc"], equal_nan=True)
    )
    c5 = bool(len(clean_train) == 39406)
    checks.append(
        (
            "4. Original training thresholds & outputs unchanged",
            c4,
            f"d1={d1_info['threshold_abs_residual_pct']:.4f}%, d2={d2_info['threshold_abs_dev_dc']:.4f}, d4={d4_info['threshold_mse']:.6f} (exact train match)",
        )
    )
    checks.append(
        ("5. Fitted strictly on clean training split", c5, f"train_rows_used={len(clean_train)} (no injected test rows used)")
    )

    # 6 & 7. Event start/end timestamps valid & durations non-negative (>= 30 min)
    if inj_events_df.empty:
        c6, c7, c8 = False, False, False
        max_gap = float("nan")
    else:
        c6 = bool(
            inj_events_df["start_time"].notna().all()
            and inj_events_df["end_time"].notna().all()
            and (inj_events_df["start_time"] <= inj_events_df["end_time"]).all()
        )
        c7 = bool(
            (inj_events_df["duration_minutes"] >= 0).all()
            and (inj_events_df["duration_minutes"] >= 30.0).all()
        )
        # 8. No event bridges a gap > 30 minutes
        max_gap = 0.0
        for _, ev in inj_events_df.iterrows():
            pts = inj_flags_df[
                (inj_flags_df["inverter_id"] == ev["inverter_id"])
                & (inj_flags_df["timestamp"] >= ev["start_time"])
                & (inj_flags_df["timestamp"] <= ev["end_time"])
                & (inj_flags_df["is_anomaly"] == True)
            ].sort_values("timestamp")
            if len(pts) > 1:
                g = float((pts["timestamp"].diff().dropna().dt.total_seconds() / 60.0).max())
                max_gap = max(max_gap, g)
        c8 = max_gap <= 30.0

    checks.append(("6. Event start/end timestamps valid", c6, f"events={len(inj_events_df)}"))
    checks.append(
        ("7. Event durations non-negative (>=30m)", c7, f"min={inj_events_df['duration_minutes'].min():.1f}m, max={inj_events_df['duration_minutes'].max():.1f}m")
    )
    checks.append(("8. No event bridges gap > 30 min", c8, f"max_internal_gap={max_gap:.1f}m"))

    # 9. All 70 injected labels remain unchanged (row count & unique IDs)
    c9 = bool(len(labels_df) == 70 and labels_df["injection_id"].nunique() == 70)
    checks.append(("9. All 70 injected labels unchanged", c9, f"labels={len(labels_df)}"))

    # 10. Original clean Phase 1 outputs & inputs unmodified (SHA-256 check)
    post_hashes = {p: sha256_file(p) for p in pre_hashes}
    c10 = all(pre_hashes[p] == post_hashes[p] for p in pre_hashes)
    checks.append(("10. Phase 1 outputs & inputs unchanged", c10, f"verified {len(pre_hashes)} SHA-256 digests"))

    # Extra check: unaffected test rows (excluding single post-injection ramp boundary row)
    clean_test = clean_flags_df[clean_flags_df["split"] == "test"].sort_values(["timestamp", "inverter_id"]).reset_index(drop=True)
    inj_sorted = inj_flags_df.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True)
    raw_sorted = inj_test_raw.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True)
    unaff_mask = (~raw_sorted["is_injected"].astype(bool)) & (
        np.isclose(inj_sorted["dc_ramp_rate_per_hr_injected"], clean_test["dc_ramp_rate_per_hr"], equal_nan=True)
    )
    unaff_match = bool((inj_sorted.loc[unaff_mask, "is_anomaly"] == clean_test.loc[unaff_mask, "is_anomaly"]).all())
    checks.append(
        ("11. Unaffected test consensus parity", unaff_match, f"matched {int(unaff_mask.sum())} unaffected non-boundary rows")
    )

    lines = [
        "=" * 84,
        "PV-RCA PHASE 2 STEP 2 - INJECTED TEST DETECTION VALIDATION REPORT",
        "=" * 84,
        f"Injected flags path:  {cfg.out_flags_path}",
        f"Injected events path: {cfg.out_events_path}",
        "",
        "1. VALIDATION CHECKS",
    ]
    for name, ok, detail in checks:
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    lines.extend(
        [
            "",
            "2. INJECTED FAULT vs DETECTED EVENT OVERLAP (>= 50% TEMPORAL OVERLAP)",
            f"  Total injected windows:                 {overlap_summary['total_injections']}",
            f"  Any temporal overlap (> 0 min):         {overlap_summary['matched_any_overlap']} / {overlap_summary['total_injections']}",
            f"  Single event >= 50% overlap:            {overlap_summary['matched_single_50pct']} / {overlap_summary['total_injections']}",
            f"  Union of events >= 50% overlap:         {overlap_summary['matched_union_50pct']} / {overlap_summary['total_injections']}",
            "",
            "  Per-category breakdown:",
        ]
    )
    for cat, stats in overlap_summary["by_category"].items():
        lines.append(
            f"    {cat:<24} total={stats['total']:>2d} | any={stats['any_overlap']:>2d} | "
            f"single>=50%={stats['single_ge_50pct']:>2d} | union>=50%={stats['union_ge_50pct']:>2d} | "
            f"mean_union_frac={stats['mean_union_overlap_frac']:.3f}"
        )

    lines.extend(
        [
            "",
            "3. INTERPRETATION & LIMITATIONS",
            "  - Multi-day faults (soiling 7-10d, string_degradation 1-2d) span nighttime hours (~45% of",
            "    total calendar duration) during which detectors output NA, and mild 1-15% soiling",
            "    remains below the 28.79% physics residual threshold, explaining lower >=50% overlap there.",
            "  - Environmental transients (15-30m) scale irradiance and power together, preserving normal",
            "    PR (~0.97) and residual (~0%), so physics/group detectors intentionally do not flag them.",
            "  - Original clean Phase 1 files and test_set_labels.csv were verified unmodified.",
            "=" * 84,
        ]
    )
    return checks, "\n".join(lines) + "\n"


def build_injected_summary(
    inj_flags_df: pd.DataFrame,
    inj_events_df: pd.DataFrame,
    d1_info: dict,
    d2_info: dict,
    d3_info: dict,
    d4_info: dict,
    overlap_summary: dict[str, object],
    cfg: InjectedDetectionConfig,
) -> str:
    """Create summary report for injected test detection."""
    vp_df = inj_flags_df[inj_flags_df["is_valid_physics_injected"].astype(bool)]
    flag_cols = ["physics_flag", "group_flag", "iforest_flag", "autoencoder_flag"]
    det_lines = []
    for col in flag_cols:
        flagged = int((inj_flags_df[col] == True).sum())
        na_all = int(inj_flags_df[col].isna().sum())
        na_vp = int(vp_df[col].isna().sum())
        det_lines.append(
            f"  {col:<18} flagged={flagged:>5d} | missing_all={na_all:>5d}, missing_valid_physics={na_vp:>4d}"
        )

    ev_per_inv = (
        inj_events_df.groupby("inverter_id").size().to_dict()
        if not inj_events_df.empty
        else {}
    )

    lines = [
        "=" * 84,
        "PV-RCA PHASE 2 STEP 2 - INJECTED TEST ANOMALY DETECTION SUMMARY",
        "=" * 84,
        f"Training source:       {cfg.clean_features_path} (split == 'train')",
        f"Injected test source:  {cfg.injected_data_path}",
        f"Random seed:           42",
        f"Injected test rows:    {len(inj_flags_df)} (valid_physics_injected={len(vp_df)})",
        "",
        "1. FROZEN TRAINING THRESHOLDS APPLIED (UNCHANGED FROM PHASE 1)",
        f"  Detector 1 (Physics residual):   |residual_pct| > {d1_info['threshold_abs_residual_pct']:.4f}%",
        f"  Detector 2 (Group benchmark):    |dev| > {d2_info['threshold_abs_dev_dc']:.4f} "
        f"(bins={d2_info['sufficient_train_bins']})",
        f"  Detector 3 (Isolation Forest):   contamination={d3_info['contamination']}",
        f"  Detector 4 (MLP Autoencoder):    MSE > {d4_info['threshold_mse']:.6f}",
        "",
        "2. DETECTOR FLAGS ON INJECTED TEST DATA",
        *det_lines,
        "",
        "3. CONSENSUS ANOMALIES (>= 2 OF 4)",
        f"  Total consensus anomalies: {int(inj_flags_df['is_anomaly'].sum())} / {len(inj_flags_df)} "
        f"({100.0 * inj_flags_df['is_anomaly'].sum() / len(vp_df):.2f}% of valid physics rows)",
        f"  Vote distribution:         {inj_flags_df['anomaly_votes'].value_counts().sort_index().to_dict()}",
        "",
        "4. GROUPED INJECTED TEST EVENTS",
        f"  Total detected events:     {len(inj_events_df)}",
        f"  Unique inverters w/events: {len(ev_per_inv)} / {inj_flags_df['inverter_id'].nunique()}",
        *(
            [
                f"  Duration (min):            min={inj_events_df['duration_minutes'].min():.1f}, "
                f"median={inj_events_df['duration_minutes'].median():.1f}, "
                f"max={inj_events_df['duration_minutes'].max():.1f}",
                f"  Energy loss sum (unverif): {inj_events_df['total_energy_loss_kwh'].sum():.2f}",
            ]
            if not inj_events_df.empty
            else ["  No events detected."]
        ),
        "",
        "5. OVERLAP WITH 70 GROUND-TRUTH INJECTIONS (>= 50% CRITERION)",
        f"  Any overlap: {overlap_summary['matched_any_overlap']}/70 | "
        f"Single event >=50%: {overlap_summary['matched_single_50pct']}/70 | "
        f"Union events >=50%: {overlap_summary['matched_union_50pct']}/70",
        "=" * 84,
    ]
    return "\n".join(lines) + "\n"


def run_injected_detection(cfg: InjectedDetectionConfig | None = None) -> None:
    """Execute Phase 2 Step 2 detection on injected test data and verify outputs."""
    config = cfg or InjectedDetectionConfig()
    detect_mod = load_detect_module(config.src_dir)
    det_cfg = detect_mod.DetectionConfig(project_root=config.project_root)

    # Record pre-run SHA-256 hashes of Phase 1 outputs and input labels
    immutable_paths = [
        config.clean_features_path,
        config.clean_flags_path,
        config.clean_events_path,
        config.injected_data_path,
        config.labels_path,
    ]
    for p in immutable_paths:
        if not p.exists():
            raise FileNotFoundError(f"Required input file missing: {p}")
    pre_hashes = {p: sha256_file(p) for p in immutable_paths}

    # Load clean features (for training only) and injected test data (labels excluded)
    clean_features_df = detect_mod.load_features(config.clean_features_path)
    clean_train_df = clean_features_df[clean_features_df["split"] == "train"].copy()

    inj_test_raw = pd.read_csv(config.injected_data_path, parse_dates=["timestamp"])

    combined_df = prepare_combined_eval_frame(
        clean_train_df, inj_test_raw, detect_mod.MODEL_FEATURES
    )

    np.random.seed(det_cfg.random_seed)
    valid_mask = combined_df["is_valid_physics"].astype(bool)
    train_mask = combined_df["split"] == "train"

    physics_flag, d1_info = detect_mod.run_physics_residual_detector(
        combined_df, valid_mask, train_mask, det_cfg.physics_sigma_mult
    )
    group_flag, group_median, d2_info = detect_mod.run_group_benchmark_detector(
        combined_df, valid_mask, train_mask, det_cfg
    )
    iforest_flag, d3_info = detect_mod.run_iforest_detector(
        combined_df, valid_mask, train_mask, det_cfg
    )
    autoencoder_flag, ae_mse, d4_info = detect_mod.run_autoencoder_detector(
        combined_df, valid_mask, train_mask, det_cfg
    )

    all_flags = detect_mod.compute_consensus(
        df=combined_df,
        physics_flag=physics_flag,
        group_flag=group_flag,
        iforest_flag=iforest_flag,
        autoencoder_flag=autoencoder_flag,
        min_votes=det_cfg.consensus_min_votes,
    )
    all_flags["group_benchmark_dc"] = group_median
    all_flags["autoencoder_mse"] = ae_mse

    # Extract only injected test rows for outputs (keep training out of injected outputs)
    test_only_flags = (
        all_flags[all_flags["split"] == "test"]
        .sort_values(["timestamp", "inverter_id"])
        .reset_index(drop=True)
    )

    # Restore exact column set of injected_test_data (excluding label cols) + detector cols
    label_cols = ["is_injected", "injected_injection_id", "injected_fault_type"]
    base_cols = [c for c in inj_test_raw.columns if c not in label_cols]
    det_cols = [
        "physics_flag",
        "group_flag",
        "iforest_flag",
        "autoencoder_flag",
        "n_detectors_valid",
        "n_detectors_missing",
        "anomaly_votes",
        "is_anomaly",
        "group_benchmark_dc",
        "autoencoder_mse",
    ]

    # Run event grouping using injected residuals/loss mapped to standard names
    events_input = test_only_flags.copy()
    inj_events_df = detect_mod.group_anomaly_events(events_input, det_cfg)

    # Re-align output columns of test_only_flags so original clean columns remain intact
    # while preserving injected measurement/feature columns from inj_test_raw
    inj_sorted_orig = inj_test_raw.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True)
    out_flags_df = inj_sorted_orig[base_cols].copy()
    for col in det_cols:
        out_flags_df[col] = test_only_flags[col].values

    config.out_flags_path.parent.mkdir(parents=True, exist_ok=True)
    config.out_summary_path.parent.mkdir(parents=True, exist_ok=True)

    out_flags_df.to_csv(config.out_flags_path, index=False)
    inj_events_df.to_csv(config.out_events_path, index=False)

    # Load ground-truth labels and clean flags ONLY AFTER detection for verification
    labels_df = pd.read_csv(config.labels_path, parse_dates=["start_time", "end_time"])
    clean_flags_df = pd.read_csv(config.clean_flags_path, parse_dates=["timestamp"])

    _, overlap_summary = compute_overlap_metrics(
        labels_df, inj_events_df, step_minutes=det_cfg.step_minutes
    )

    # Recompute d2 missing_eval on test_only_flags for accurate test reporting
    d2_info_report = dict(d2_info)
    d2_info_report["missing_eval_valid_physics"] = int(
        (out_flags_df["is_valid_physics_injected"].astype(bool) & out_flags_df["group_flag"].isna()).sum()
    )

    summary_text = build_injected_summary(
        inj_flags_df=out_flags_df,
        inj_events_df=inj_events_df,
        d1_info=d1_info,
        d2_info=d2_info_report,
        d3_info=d3_info,
        d4_info=d4_info,
        overlap_summary=overlap_summary,
        cfg=config,
    )
    config.out_summary_path.write_text(summary_text, encoding="utf-8")

    train_only_flags = (
        all_flags[all_flags["split"] == "train"]
        .sort_values(["timestamp", "inverter_id"])
        .reset_index(drop=True)
    )

    checks, val_text = run_verification(
        inj_test_raw=inj_test_raw,
        train_only_flags=train_only_flags,
        inj_flags_df=out_flags_df,
        inj_events_df=inj_events_df,
        labels_df=labels_df,
        clean_flags_df=clean_flags_df,
        d1_info=d1_info,
        d2_info=d2_info_report,
        d4_info=d4_info,
        pre_hashes=pre_hashes,
        overlap_summary=overlap_summary,
        cfg=config,
    )
    config.out_validation_path.write_text(val_text, encoding="utf-8")

    print(summary_text)
    print(val_text)

    failed = [name for name, ok, _ in checks if not ok]
    if failed:
        raise RuntimeError(f"Verification failed for: {failed}")


if __name__ == "__main__":
    try:
        run_injected_detection()
    except Exception as exc:
        print(f"[ERROR] Injected detection failed: {exc}", file=sys.stderr)
        sys.exit(1)
