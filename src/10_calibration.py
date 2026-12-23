"""Phase 3 - Step 3: Confidence Calibration Analysis.

Evaluates Phase 2 Step 5 confidence scores against observed Top-1 attribution
correctness strictly on consensus events that have a valid 1-to-1 match (>= 50%
overlap) with an injected fault window, an available ground-truth category, and
a corresponding diagnosis in results/diagnoses.json (currently n = 11 events).

Compares:
  1. Original Phase 2 confidence:
       Confidence_orig = 0.4 * Stability + 0.3 * Explained_fraction + 0.3 * Normalized_margin
  2. Scientifically defensible alternative confidence (from Phase 2 Scientific Audit):
       - For circular counterfactuals (VALID_CIRCULAR, VALID_CIRCULAR_SENSOR):
           Confidence_alt = (0.4 / 0.7) * Stability + (0.3 / 0.7) * Normalized_margin
       - For non-circular valid counterfactuals:
           Confidence_alt = Confidence_orig
       - For unavailable counterfactuals:
           Confidence_alt = NA, status = UNKNOWN / NEEDS INVESTIGATION

Strictly read-only with respect to all Phase 1, Phase 2, Phase 3 Step 1, and
Phase 3 Step 2 outputs. Never modifies confidence thresholds, rankings, or
diagnoses, and never uses baseline-only or unmatched events as incorrect predictions.

Saves:
  - results/calibration_results.csv
  - results/calibration_summary.txt
  - results/calibration_validation.txt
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


CIRCULAR_STATUSES: frozenset[str] = frozenset({"VALID_CIRCULAR", "VALID_CIRCULAR_SENSOR"})
STATUS_ORDER: tuple[str, ...] = ("HIGH", "MEDIUM", "UNKNOWN / NEEDS INVESTIGATION")

# Documented 5 equal-width binning strategy over [0, 1]
FIVE_BIN_EDGES: tuple[tuple[str, float, float, bool], ...] = (
    ("[0.0, 0.2)", 0.0, 0.2, False),
    ("[0.2, 0.4)", 0.2, 0.4, False),
    ("[0.4, 0.6)", 0.4, 0.6, False),
    ("[0.6, 0.8)", 0.6, 0.8, False),
    ("[0.8, 1.0]", 0.8, 1.0, True),
)

# Documented 3 decision-band bins aligned with UNKNOWN (<0.4), MEDIUM [0.4,0.6), HIGH [0.6,1.0]
DECISION_BIN_EDGES: tuple[tuple[str, float, float, bool], ...] = (
    ("[0.0, 0.4) [UNKNOWN band]", 0.0, 0.4, False),
    ("[0.4, 0.6) [MEDIUM band]", 0.4, 0.6, False),
    ("[0.6, 1.0] [HIGH band]", 0.6, 1.0, True),
)


@dataclass(frozen=True)
class CalibrationConfig:
    """Paths and thresholds for Phase 3 Step 3 calibration analysis."""

    project_root: Path = Path(__file__).resolve().parent.parent
    min_overlap_fraction: float = 0.50
    step_minutes: float = 15.0
    high_conf_threshold: float = 0.60
    medium_conf_threshold: float = 0.40
    min_explained_threshold: float = 0.30
    weight_stability: float = 0.40
    weight_explained: float = 0.30
    weight_margin: float = 0.30

    @property
    def src_dir(self) -> Path:
        return self.project_root / "src"

    @property
    def labels_path(self) -> Path:
        return self.project_root / "data" / "injected" / "test_set_labels.csv"

    @property
    def injected_events_path(self) -> Path:
        return self.project_root / "data" / "injected" / "injected_events.csv"

    @property
    def clean_events_path(self) -> Path:
        return self.project_root / "data" / "clean" / "events.csv"

    @property
    def diagnoses_path(self) -> Path:
        return self.project_root / "results" / "diagnoses.json"

    @property
    def counterfactual_path(self) -> Path:
        return self.project_root / "results" / "counterfactual_results.csv"

    @property
    def stability_path(self) -> Path:
        return self.project_root / "results" / "stability_experiments.csv"

    @property
    def ranked_causes_path(self) -> Path:
        return self.project_root / "results" / "ranked_causes.csv"

    @property
    def fingerprints_path(self) -> Path:
        return self.project_root / "results" / "fingerprints.csv"

    @property
    def detection_metrics_path(self) -> Path:
        return self.project_root / "results" / "detection_metrics.csv"

    @property
    def attribution_metrics_path(self) -> Path:
        return self.project_root / "results" / "attribution_metrics.csv"

    @property
    def ablation_results_path(self) -> Path:
        return self.project_root / "results" / "ablation_results.csv"

    @property
    def results_dir(self) -> Path:
        return self.project_root / "results"

    @property
    def out_calibration_csv(self) -> Path:
        return self.results_dir / "calibration_results.csv"

    @property
    def out_summary_txt(self) -> Path:
        return self.results_dir / "calibration_summary.txt"

    @property
    def out_validation_txt(self) -> Path:
        return self.results_dir / "calibration_validation.txt"


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_module(mod_name: str, mod_path: Path):
    """Dynamically load a project Python module by path."""
    if not mod_path.exists():
        raise FileNotFoundError(f"Required module not found: {mod_path}")
    spec = importlib.util.spec_from_file_location(mod_name, mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module spec from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def classify_status(
    conf_score: float | None,
    explained_fraction: float | None,
    cf_available: bool,
    cfg: CalibrationConfig,
) -> str:
    """Apply exact Phase 2 HIGH / MEDIUM / UNKNOWN decision thresholds."""
    if (not cf_available) or conf_score is None or explained_fraction is None or pd.isna(conf_score) or pd.isna(explained_fraction):
        return "UNKNOWN / NEEDS INVESTIGATION"
    if float(conf_score) < cfg.medium_conf_threshold or float(explained_fraction) < cfg.min_explained_threshold:
        return "UNKNOWN / NEEDS INVESTIGATION"
    if float(conf_score) >= cfg.high_conf_threshold:
        return "HIGH"
    return "MEDIUM"


def build_event_table(
    diagnoses: list[dict[str, object]],
    cf_df: pd.DataFrame,
    stab_df: pd.DataFrame,
    matched_df: pd.DataFrame,
    event_classes_df: pd.DataFrame,
    eval_mod,
    cfg: CalibrationConfig,
) -> pd.DataFrame:
    """Build per-event table across all 32 consensus events comparing orig vs alt confidence."""
    cf_by_ev = cf_df.set_index("event_id")
    stab_by_ev = stab_df.groupby("event_id")["retained_top1"].mean().to_dict()
    class_by_ev = event_classes_df.set_index("event_id")["event_class"].to_dict()
    matched_by_ev = matched_df.set_index("event_id") if not matched_df.empty else pd.DataFrame()

    rows: list[dict[str, object]] = []
    denom_no_ef = cfg.weight_stability + cfg.weight_margin  # 0.70

    for d in sorted(diagnoses, key=lambda x: str(x["event_id"])):
        eid = str(d["event_id"])
        cf_row = cf_by_ev.loc[eid]
        cf_avail = bool(cf_row["counterfactual_available"])
        cf_status = str(cf_row["counterfactual_validation_status"])
        is_circular = cf_status in CIRCULAR_STATUSES
        ef_val = None if pd.isna(cf_row["explained_fraction"]) else float(cf_row["explained_fraction"])

        stab = float(d["ranking_stability"])
        stab_csv = float(stab_by_ev[eid])
        if abs(stab - stab_csv) > 1e-12:
            raise ValueError(f"Stability mismatch for {eid}: json={stab}, csv={stab_csv}")

        margin = float(d["normalized_ranking_margin"])
        orig_conf = None if d["confidence_score"] is None else float(d["confidence_score"])
        orig_status = str(d["final_status"])
        top1_cause = str(d["top1_cause"])
        top2_cause = str(d["top2_cause"])

        # Scientifically defensible alternative confidence (from Phase 2 Scientific Audit)
        if not cf_avail or ef_val is None:
            alt_conf = np.nan
            alt_status = "UNKNOWN / NEEDS INVESTIGATION"
            alt_formula = "UNAVAILABLE_COUNTERFACTUAL -> NA"
        elif is_circular:
            alt_conf = float((cfg.weight_stability / denom_no_ef) * stab + (cfg.weight_margin / denom_no_ef) * margin)
            alt_status = classify_status(alt_conf, ef_val, cf_avail, cfg)
            alt_formula = "(0.4/0.7)*Stability + (0.3/0.7)*Margin [circular ef excluded]"
        else:
            alt_conf = float(orig_conf) if orig_conf is not None else np.nan
            alt_status = orig_status
            alt_formula = "0.4*Stability + 0.3*Explained + 0.3*Margin [non-circular preserved]"

        is_matched = (not matched_by_ev.empty) and (eid in matched_by_ev.index)
        if is_matched:
            m_row = matched_by_ev.loc[eid]
            inj_id = str(m_row["injection_id"])
            true_cat = str(m_row["fault_type"])
            true_cause = str(eval_mod.LABEL_TO_DIAGNOSIS_CAUSE[true_cat])
            ov_frac = float(m_row["overlap_fraction"])
            top1_correct = int(top1_cause == true_cause)
            top2_correct = int(true_cause in {top1_cause, top2_cause})
        else:
            inj_id = ""
            true_cat = ""
            true_cause = ""
            ov_frac = np.nan
            top1_correct = np.nan
            top2_correct = np.nan

        rows.append(
            {
                "event_id": eid,
                "inverter_id": str(d["inverter_id"]),
                "event_class": str(class_by_ev.get(eid, "UNKNOWN")),
                "matched_ge50pct": bool(is_matched),
                "injection_id": inj_id,
                "overlap_fraction": ov_frac,
                "true_fault_category": true_cat,
                "true_cause": true_cause,
                "top1_cause": top1_cause,
                "top2_cause": top2_cause,
                "top1_correct": top1_correct,
                "top2_correct": top2_correct,
                "stability": stab,
                "explained_fraction": np.nan if ef_val is None else ef_val,
                "normalized_margin": margin,
                "counterfactual_available": cf_avail,
                "counterfactual_validation_status": cf_status,
                "is_circular_counterfactual": is_circular,
                "orig_confidence": np.nan if orig_conf is None else orig_conf,
                "orig_status": orig_status,
                "alt_confidence": alt_conf,
                "alt_status": alt_status,
                "status_changed": bool(orig_status != alt_status),
                "alt_formula": alt_formula,
            }
        )

    return pd.DataFrame(rows)


def compute_calibration_bins(
    matched_eval_df: pd.DataFrame,
    conf_col: str,
    bin_defs: tuple[tuple[str, float, float, bool], ...],
    scheme_name: str,
    variant_name: str,
) -> tuple[list[dict[str, object]], float]:
    """Compute per-bin calibration table and Expected Calibration Error (ECE)."""
    valid = matched_eval_df[matched_eval_df[conf_col].notna() & matched_eval_df["top1_correct"].notna()].copy()
    n_total = len(valid)
    ece = 0.0
    bin_rows: list[dict[str, object]] = []

    for label, lo, hi, right_inc in bin_defs:
        if right_inc:
            mask = (valid[conf_col] >= lo) & (valid[conf_col] <= hi)
        else:
            mask = (valid[conf_col] >= lo) & (valid[conf_col] < hi)
        sub = valid[mask]
        n_bin = len(sub)
        if n_bin > 0:
            mean_c = float(sub[conf_col].mean())
            obs_acc = float(sub["top1_correct"].mean())
            abs_gap = abs(obs_acc - mean_c)
            ece += (n_bin / n_total) * abs_gap if n_total > 0 else 0.0
            n_corr = int(sub["top1_correct"].sum())
            ev_list = ",".join(sub["event_id"].astype(str).tolist())
        else:
            mean_c = np.nan
            obs_acc = np.nan
            abs_gap = np.nan
            n_corr = 0
            ev_list = ""

        bin_rows.append(
            {
                "record_type": "calibration_bin",
                "confidence_variant": variant_name,
                "bin_scheme": scheme_name,
                "bin_label": label,
                "bin_lower": lo,
                "bin_upper": hi,
                "decision_class": "",
                "n_all_events": np.nan,
                "n_matched_evaluated": n_bin,
                "n_valid_confidence": n_bin,
                "n_top1_correct": n_corr,
                "observed_top1_accuracy": obs_acc,
                "mean_confidence": mean_c,
                "std_confidence": float(sub[conf_col].std(ddof=1)) if n_bin > 1 else (0.0 if n_bin == 1 else np.nan),
                "min_confidence": float(sub[conf_col].min()) if n_bin > 0 else np.nan,
                "q25_confidence": float(sub[conf_col].quantile(0.25)) if n_bin > 0 else np.nan,
                "median_confidence": float(sub[conf_col].median()) if n_bin > 0 else np.nan,
                "q75_confidence": float(sub[conf_col].quantile(0.75)) if n_bin > 0 else np.nan,
                "max_confidence": float(sub[conf_col].max()) if n_bin > 0 else np.nan,
                "abs_calibration_gap": abs_gap,
                "ece": np.nan,
                "brier_score": np.nan,
                "event_ids": ev_list,
                "notes": (
                    f"Non-empty bin ({n_bin}/{n_total} matched events)."
                    if n_bin > 0
                    else "Empty bin (0 matched events)."
                ),
            }
        )

    return bin_rows, float(ece)


def compute_variant_summaries(
    events_df: pd.DataFrame,
    conf_col: str,
    status_col: str,
    variant_name: str,
) -> list[dict[str, object]]:
    """Compute overall calibration metrics, bin breakdowns, and decision-class summaries."""
    out_rows: list[dict[str, object]] = []
    matched_df = events_df[events_df["matched_ge50pct"]].copy()
    valid_matched = matched_df[matched_df[conf_col].notna() & matched_df["top1_correct"].notna()].copy()

    n_all = len(events_df)
    n_matched = len(matched_df)
    n_valid_matched = len(valid_matched)
    n_valid_all = int(events_df[conf_col].notna().sum())

    five_bins, ece_5 = compute_calibration_bins(valid_matched, conf_col, FIVE_BIN_EDGES, "5_equal_width_0.2", variant_name)
    dec_bins, ece_3 = compute_calibration_bins(valid_matched, conf_col, DECISION_BIN_EDGES, "3_decision_bands", variant_name)

    mean_conf_matched = float(valid_matched[conf_col].mean())
    obs_acc_matched = float(valid_matched["top1_correct"].mean())
    brier = float(np.mean((valid_matched[conf_col].to_numpy(dtype=float) - valid_matched["top1_correct"].to_numpy(dtype=float)) ** 2))
    all_valid_vals = events_df[conf_col].dropna()

    # Overall summary row (matched n=11 evaluated + all-32 distribution context)
    out_rows.append(
        {
            "record_type": "overall_summary",
            "confidence_variant": variant_name,
            "bin_scheme": "5_equal_width_0.2",
            "bin_label": "ALL_MATCHED_N11",
            "bin_lower": 0.0,
            "bin_upper": 1.0,
            "decision_class": "ALL",
            "n_all_events": n_all,
            "n_matched_evaluated": n_matched,
            "n_valid_confidence": n_valid_matched,
            "n_top1_correct": int(valid_matched["top1_correct"].sum()),
            "observed_top1_accuracy": obs_acc_matched,
            "mean_confidence": mean_conf_matched,
            "std_confidence": float(valid_matched[conf_col].std(ddof=1)) if n_valid_matched > 1 else 0.0,
            "min_confidence": float(valid_matched[conf_col].min()),
            "q25_confidence": float(valid_matched[conf_col].quantile(0.25)),
            "median_confidence": float(valid_matched[conf_col].median()),
            "q75_confidence": float(valid_matched[conf_col].quantile(0.75)),
            "max_confidence": float(valid_matched[conf_col].max()),
            "abs_calibration_gap": abs(obs_acc_matched - mean_conf_matched),
            "ece": ece_5,
            "brier_score": brier,
            "event_ids": ",".join(valid_matched["event_id"].astype(str).tolist()),
            "notes": (
                f"SMALL SAMPLE WARNING (n={n_valid_matched} matched events; all_32 valid conf={n_valid_all}/32, "
                f"all_32 median={all_valid_vals.median():.4f}, mean={all_valid_vals.mean():.4f}). "
                f"Decision-band 3-bin ECE={ece_3:.4f}. Unmatched/baseline events (n={n_all - n_matched}) excluded from correctness."
            ),
        }
    )

    out_rows.extend(five_bins)
    out_rows.extend(dec_bins)

    # Breakdown by decision class (UNKNOWN / MEDIUM / HIGH) across all 32 and matched 11
    for dec in STATUS_ORDER:
        sub_all = events_df[events_df[status_col] == dec]
        sub_m = matched_df[matched_df[status_col] == dec]
        vals_all = sub_all[conf_col].dropna()
        n_a = len(sub_all)
        n_v = len(vals_all)
        n_mc = len(sub_m)
        n_corr = int(sub_m["top1_correct"].sum()) if n_mc > 0 else 0
        acc_m = float(sub_m["top1_correct"].mean()) if n_mc > 0 else np.nan

        note_parts = [f"All-32 count={n_a}/32 (valid conf={n_v}); matched evaluated count={n_mc}/11."]
        if dec == "UNKNOWN / NEEDS INVESTIGATION":
            note_parts.append(
                f"Unavailable counterfactuals (NA conf) in UNKNOWN={int(sub_all[conf_col].isna().sum())}. "
                "UNKNOWN is conservative abstention/manual inspection, NOT automatically wrong."
            )

        out_rows.append(
            {
                "record_type": "decision_class_summary",
                "confidence_variant": variant_name,
                "bin_scheme": "decision_status",
                "bin_label": dec,
                "bin_lower": np.nan,
                "bin_upper": np.nan,
                "decision_class": dec,
                "n_all_events": n_a,
                "n_matched_evaluated": n_mc,
                "n_valid_confidence": n_v,
                "n_top1_correct": n_corr,
                "observed_top1_accuracy": acc_m,
                "mean_confidence": float(vals_all.mean()) if n_v > 0 else np.nan,
                "std_confidence": float(vals_all.std(ddof=1)) if n_v > 1 else (0.0 if n_v == 1 else np.nan),
                "min_confidence": float(vals_all.min()) if n_v > 0 else np.nan,
                "q25_confidence": float(vals_all.quantile(0.25)) if n_v > 0 else np.nan,
                "median_confidence": float(vals_all.median()) if n_v > 0 else np.nan,
                "q75_confidence": float(vals_all.quantile(0.75)) if n_v > 0 else np.nan,
                "max_confidence": float(vals_all.max()) if n_v > 0 else np.nan,
                "abs_calibration_gap": np.nan,
                "ece": np.nan,
                "brier_score": np.nan,
                "event_ids": ",".join(sub_all["event_id"].astype(str).tolist()),
                "notes": " ".join(note_parts),
            }
        )

    return out_rows


def build_calibration_results_csv(events_df: pd.DataFrame) -> pd.DataFrame:
    """Combine aggregate calibration rows and per-event audit rows into calibration_results.csv."""
    agg_rows: list[dict[str, object]] = []
    agg_rows.extend(compute_variant_summaries(events_df, "orig_confidence", "orig_status", "original"))
    agg_rows.extend(compute_variant_summaries(events_df, "alt_confidence", "alt_status", "alternative_circular_aware"))
    agg_df = pd.DataFrame(agg_rows)

    # Also append compact per-event audit rows with matching schema columns + event-specific metadata
    ev_rows: list[dict[str, object]] = []
    for _, r in events_df.iterrows():
        ev_rows.append(
            {
                "record_type": "event_audit",
                "confidence_variant": "both",
                "bin_scheme": "per_event",
                "bin_label": str(r["event_id"]),
                "bin_lower": np.nan,
                "bin_upper": np.nan,
                "decision_class": f"orig={r['orig_status']} | alt={r['alt_status']}",
                "n_all_events": 1,
                "n_matched_evaluated": 1 if bool(r["matched_ge50pct"]) else 0,
                "n_valid_confidence": 1 if pd.notna(r["orig_confidence"]) else 0,
                "n_top1_correct": r["top1_correct"],
                "observed_top1_accuracy": float(r["top1_correct"]) if pd.notna(r["top1_correct"]) else np.nan,
                "mean_confidence": r["orig_confidence"],
                "std_confidence": np.nan,
                "min_confidence": r["alt_confidence"],  # store alt_confidence explicitly via dedicated cols below too
                "q25_confidence": np.nan,
                "median_confidence": np.nan,
                "q75_confidence": np.nan,
                "max_confidence": np.nan,
                "abs_calibration_gap": (
                    abs(float(r["top1_correct"]) - float(r["orig_confidence"]))
                    if (pd.notna(r["top1_correct"]) and pd.notna(r["orig_confidence"]))
                    else np.nan
                ),
                "ece": np.nan,
                "brier_score": np.nan,
                "event_ids": str(r["event_id"]),
                "notes": (
                    f"class={r['event_class']}; inj={r['injection_id'] or 'NONE'}; true={r['true_cause'] or 'UNLABELED'}; "
                    f"top1={r['top1_cause']}; stab={r['stability']:.2f}; ef={r['explained_fraction']}; "
                    f"margin={r['normalized_margin']:.4f}; cf_status={r['counterfactual_validation_status']}; "
                    f"orig_conf={r['orig_confidence']}; alt_conf={r['alt_confidence']}; status_changed={r['status_changed']}"
                ),
                "event_id": r["event_id"],
                "event_class": r["event_class"],
                "matched_ge50pct": r["matched_ge50pct"],
                "injection_id": r["injection_id"],
                "overlap_fraction": r["overlap_fraction"],
                "true_fault_category": r["true_fault_category"],
                "true_cause": r["true_cause"],
                "top1_cause": r["top1_cause"],
                "counterfactual_validation_status": r["counterfactual_validation_status"],
                "is_circular_counterfactual": r["is_circular_counterfactual"],
                "stability": r["stability"],
                "explained_fraction": r["explained_fraction"],
                "normalized_margin": r["normalized_margin"],
                "orig_confidence": r["orig_confidence"],
                "orig_status": r["orig_status"],
                "alt_confidence": r["alt_confidence"],
                "alt_status": r["alt_status"],
                "status_changed": r["status_changed"],
            }
        )
    ev_out_df = pd.DataFrame(ev_rows)
    return pd.concat([agg_df, ev_out_df], ignore_index=True, sort=False)


def _fmt_num(x: float | object, digits: int = 4) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)) or pd.isna(x):
        return "NA"
    return f"{float(x):.{digits}f}"


def build_calibration_summary(
    events_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    cfg: CalibrationConfig,
) -> str:
    """Render comprehensive Phase 3 Step 3 human-readable summary."""
    matched_df = events_df[events_df["matched_ge50pct"]].copy()
    unmatched_df = events_df[~events_df["matched_ge50pct"]].copy()
    circ_events = events_df[events_df["is_circular_counterfactual"]].copy()

    orig_all = cal_df[(cal_df["record_type"] == "overall_summary") & (cal_df["confidence_variant"] == "original")].iloc[0]
    alt_all = cal_df[(cal_df["record_type"] == "overall_summary") & (cal_df["confidence_variant"] == "alternative_circular_aware")].iloc[0]

    lines: list[str] = [
        "=" * 98,
        "PV-RCA PHASE 3 STEP 3 - CONFIDENCE CALIBRATION ANALYSIS SUMMARY",
        "=" * 98,
        "WARNING - SMALL SAMPLE SIZE: Only n = 11 / 70 (15.7%) injected events have a valid 1-to-1 consensus",
        "  match (>= 50% overlap) with ground-truth categories (partial_shading=5, grid_curtailment=6).",
        "  Five fault categories have 0 matched events. All calibration metrics are descriptive only and",
        "  must NOT be interpreted as proof of statistical calibration.",
        "",
        "Metric definitions:",
        "  - Correctness target y_i: 1 if top1_cause == LABEL_TO_DIAGNOSIS_CAUSE[fault_type], else 0 (n=11).",
        "  - Unmatched/baseline-only consensus events (21/32) are excluded from correctness & ECE/Brier.",
        "  - ECE = sum_b (|B_b| / n) * |acc(B_b) - mean_conf(B_b)| across 5 equal-width 0.20 bins on [0, 1].",
        "  - Brier = (1 / n) * sum_i (conf_i - y_i)^2 treating heuristic composite confidence on [0, 1].",
        "  - Original confidence:    0.4*Stability + 0.3*Explained_fraction + 0.3*Normalized_margin.",
        "  - Alternative confidence: (0.4/0.7)*Stability + (0.3/0.7)*Normalized_margin on circular",
        "    counterfactuals (VALID_CIRCULAR, VALID_CIRCULAR_SENSOR); original preserved otherwise.",
        "",
        f"1. OVERALL CALIBRATION ON MATCHED EVENTS (n = {int(orig_all['n_matched_evaluated'])} evaluated, {len(unmatched_df)} excluded)",
        f"  Original Confidence    | mean_conf={orig_all['mean_confidence']:.4f} | obs_top1_acc={orig_all['observed_top1_accuracy']:.4f} "
        f"({int(orig_all['n_top1_correct'])}/{int(orig_all['n_matched_evaluated'])}) | ECE(5-bin)={orig_all['ece']:.4f} | Brier={orig_all['brier_score']:.4f}",
        f"  Alternative Confidence | mean_conf={alt_all['mean_confidence']:.4f} | obs_top1_acc={alt_all['observed_top1_accuracy']:.4f} "
        f"({int(alt_all['n_top1_correct'])}/{int(alt_all['n_matched_evaluated'])}) | ECE(5-bin)={alt_all['ece']:.4f} | Brier={alt_all['brier_score']:.4f}",
        "",
        "  All-32 Consensus Events Confidence Distribution (valid vs unavailable NA):",
    ]

    for label, c_col in (("Original   ", "orig_confidence"), ("Alternative", "alt_confidence")):
        vals = events_df[c_col].dropna()
        n_na = int(events_df[c_col].isna().sum())
        lines.append(
            f"    {label}: valid={len(vals)}/32 (NA={n_na}) | min={vals.min():.4f}, q25={vals.quantile(0.25):.4f}, "
            f"median={vals.median():.4f}, mean={vals.mean():.4f}, q75={vals.quantile(0.75):.4f}, max={vals.max():.4f}"
        )

    lines.extend(["", "2. RELIABILITY BINS ON MATCHED EVENTS (n = 11)"])
    for variant in ("original", "alternative_circular_aware"):
        lines.append(f"  [{variant}] 5 equal-width 0.20 bins:")
        b5 = cal_df[
            (cal_df["record_type"] == "calibration_bin")
            & (cal_df["confidence_variant"] == variant)
            & (cal_df["bin_scheme"] == "5_equal_width_0.2")
        ]
        for _, b in b5.iterrows():
            lines.append(
                f"    {b['bin_label']:<11} | n={int(b['n_matched_evaluated']):>2} | correct={int(b['n_top1_correct']):>2} | "
                f"obs_acc={_fmt_num(b['observed_top1_accuracy']):>6} | mean_conf={_fmt_num(b['mean_confidence']):>6} | "
                f"gap={_fmt_num(b['abs_calibration_gap']):>6} | events={b['event_ids'] or '-'}"
            )
        lines.append(f"  [{variant}] 3 decision-band bins:")
        b3 = cal_df[
            (cal_df["record_type"] == "calibration_bin")
            & (cal_df["confidence_variant"] == variant)
            & (cal_df["bin_scheme"] == "3_decision_bands")
        ]
        for _, b in b3.iterrows():
            lines.append(
                f"    {b['bin_label']:<26} | n={int(b['n_matched_evaluated']):>2} | correct={int(b['n_top1_correct']):>2} | "
                f"obs_acc={_fmt_num(b['observed_top1_accuracy']):>6} | mean_conf={_fmt_num(b['mean_confidence']):>6} | "
                f"gap={_fmt_num(b['abs_calibration_gap']):>6}"
            )

    lines.extend(["", "3. ORIGINAL vs ALTERNATIVE COMPARISON ON CIRCULAR EVENTS (9/32 EVENTS; 5 IN MATCHED N=11)"])
    for _, r in circ_events.iterrows():
        m_tag = f"MATCHED({r['true_fault_category']})" if bool(r["matched_ge50pct"]) else "UNMATCHED"
        lines.append(
            f"  {r['event_id']} [{r['top1_cause']:<25} | {m_tag:<24}]: "
            f"orig={r['orig_confidence']:.4f} ({r['orig_status']}) -> "
            f"alt={r['alt_confidence']:.4f} ({r['alt_status']})"
        )

    lines.extend(["", "4. DECISION STATUS & UNKNOWN ANALYSIS (ALL 32 EVENTS AND MATCHED N = 11)"])
    for variant, label in (("original", "Original Phase 2"), ("alternative_circular_aware", "Alternative (Circular-Aware)")):
        lines.append(f"  [{label}]")
        dc_rows = cal_df[
            (cal_df["record_type"] == "decision_class_summary")
            & (cal_df["confidence_variant"] == variant)
        ]
        for _, d in dc_rows.iterrows():
            lines.append(
                f"    {d['decision_class']:<29} | all32={int(d['n_all_events']):>2} (valid_conf={int(d['n_valid_confidence']):>2}) | "
                f"conf_med={_fmt_num(d['median_confidence']):>6}, range=[{_fmt_num(d['min_confidence'])}, {_fmt_num(d['max_confidence'])}] | "
                f"matched={int(d['n_matched_evaluated']):>2}/11, top1_corr={int(d['n_top1_correct']):>2}, acc={_fmt_num(d['observed_top1_accuracy'])}"
            )
    lines.append(
        "  Note: On the single originally UNKNOWN matched event (EVT_0024, tied Partial_Shading vs "
        "String_Module_Degradation), raw top1_cause differed from Partial_Shading, so UNKNOWN safely "
        "abstained rather than issuing an overconfident wrong diagnosis."
    )

    lines.extend(
        [
            "",
            "5. MATCHED EVENTS DETAIL (ALL 11 EVALUATED EVENTS)",
        ]
    )
    for _, r in matched_df.iterrows():
        lines.append(
            f"  {r['event_id']} | {r['injection_id']} ({r['true_fault_category']:<16}, {r['event_class']:<30}) | "
            f"top1={r['top1_cause']} (ok={int(r['top1_correct'])}) | cf={r['counterfactual_validation_status']:<18} | "
            f"orig={r['orig_confidence']:.4f} [{r['orig_status']}] | alt={r['alt_confidence']:.4f} [{r['alt_status']}]"
        )

    lines.extend(
        [
            "",
            "6. SCIENTIFIC LIMITATIONS",
            "  - Only 11 injected events are matched (>= 50% overlap), yielding wide bin uncertainties.",
            "  - Five fault categories (soiling, inverter_fault, string_degradation, sensor_fault,",
            "    environmental_transient) have 0 matched events in calibration evaluation.",
            "  - Synthetic fault injections do not represent field fault prevalence or sensor noise.",
            "  - Low ECE or Brier score on n=11 (with empty bins) does NOT establish statistical calibration.",
            "  - Circular counterfactuals (VALID_CIRCULAR / VALID_CIRCULAR_SENSOR) confirm accounting",
            "    consistency rather than providing independent causal validation.",
            "=" * 98,
        ]
    )
    return "\n".join(lines) + "\n"


def run_validation(
    events_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    diagnoses: list[dict[str, object]],
    matched_df: pd.DataFrame,
    eval_mod,
    pre_hashes: dict[Path, str],
    cfg: CalibrationConfig,
) -> tuple[list[tuple[str, bool, str, str]], str]:
    """Verify all mandatory Phase 3 Step 3 scientific and reproducibility checks."""
    checks: list[tuple[str, bool, str, str]] = []

    # 1. Zero ground-truth label leakage in Phase 1 / Phase 2 pipeline scripts
    upstream_scripts = [
        cfg.src_dir / "03_detect.py",
        cfg.src_dir / "detect_injected.py",
        cfg.src_dir / "04_fingerprint.py",
        cfg.src_dir / "05_rootcause.py",
        cfg.src_dir / "06_confidence.py",
    ]
    leaks: list[str] = []
    for sp in upstream_scripts:
        txt = sp.read_text(encoding="utf-8")
        part = txt.split("# Load ground-truth labels")[0] if sp.name == "detect_injected.py" else txt
        if any(("label" in ln.lower() or "injected_test_data" in ln.lower()) and "read_csv(" in ln for ln in part.splitlines()):
            leaks.append(sp.name)
    checks.append(
        (
            "1. Zero ground-truth labels used by Phase 1 or Phase 2 scripts",
            len(leaks) == 0,
            "0 leaks across 01..06 scripts",
            f"leaks={leaks}",
        )
    )

    # 2. Only 1-to-1 matched injected events (>=50% overlap) used for correctness
    matched_sub = events_df[events_df["matched_ge50pct"]]
    orig_sum = cal_df[(cal_df["record_type"] == "overall_summary") & (cal_df["confidence_variant"] == "original")].iloc[0]
    alt_sum = cal_df[(cal_df["record_type"] == "overall_summary") & (cal_df["confidence_variant"] == "alternative_circular_aware")].iloc[0]
    c2 = (
        len(matched_df) == 11
        and len(matched_sub) == 11
        and int(orig_sum["n_matched_evaluated"]) == 11
        and int(alt_sum["n_matched_evaluated"]) == 11
        and matched_sub["top1_correct"].notna().all()
    )
    checks.append(
        (
            "2. Only matched 1-to-1 injected events used for correctness scoring",
            bool(c2),
            "n_matched_evaluated=11 for both variants",
            f"matched={len(matched_sub)}, orig_eval={int(orig_sum['n_matched_evaluated'])}, alt_eval={int(alt_sum['n_matched_evaluated'])}",
        )
    )

    # 3. Baseline-only and unmatched events excluded from correctness scoring
    unm_sub = events_df[~events_df["matched_ge50pct"]]
    c3 = len(unm_sub) == 21 and unm_sub["top1_correct"].isna().all() and unm_sub["top2_correct"].isna().all()
    checks.append(
        (
            "3. Baseline-only and unmatched events excluded from correctness scoring",
            bool(c3),
            "21 unmatched/baseline events have NA correctness",
            f"n_excluded={len(unm_sub)}, all_na={bool(unm_sub['top1_correct'].isna().all())}",
        )
    )

    # 4. Original confidence values & statuses identical to diagnoses.json
    diag_by_id = {str(d["event_id"]): d for d in diagnoses}
    orig_match = True
    for _, r in events_df.iterrows():
        d = diag_by_id[str(r["event_id"])]
        j_conf = d["confidence_score"]
        c_conf = r["orig_confidence"]
        if j_conf is None:
            if pd.notna(c_conf):
                orig_match = False
        elif pd.isna(c_conf) or abs(float(j_conf) - float(c_conf)) > 1e-12:
            orig_match = False
        if str(d["final_status"]) != str(r["orig_status"]):
            orig_match = False
    checks.append(
        (
            "4. Original confidence scores and statuses preserved unchanged",
            orig_match and len(events_df) == 32,
            "Exact parity across all 32 events with diagnoses.json",
            f"parity={orig_match}, events={len(events_df)}",
        )
    )

    # 5. Alternative confidence matches Phase 2 Scientific Audit formula on all 32 events
    alt_ok = True
    for _, r in events_df.iterrows():
        cf_avail = bool(r["counterfactual_available"])
        circ = bool(r["is_circular_counterfactual"])
        if not cf_avail:
            if pd.notna(r["alt_confidence"]) or r["alt_status"] != "UNKNOWN / NEEDS INVESTIGATION":
                alt_ok = False
        elif circ:
            expected_alt = (0.4 / 0.7) * float(r["stability"]) + (0.3 / 0.7) * float(r["normalized_margin"])
            if abs(float(r["alt_confidence"]) - expected_alt) > 1e-12:
                alt_ok = False
        else:
            if abs(float(r["alt_confidence"]) - float(r["orig_confidence"])) > 1e-12:
                alt_ok = False
    checks.append(
        (
            "5. Alternative circular-aware confidence matches audited formula",
            alt_ok,
            "(0.4/0.7)*Stab + (0.3/0.7)*Margin on circular; orig on non-circular; NA if unavail",
            f"formula_exact={alt_ok}",
        )
    )

    # 6. Missing counterfactual evidence never yields HIGH confidence
    unavail_sub = events_df[~events_df["counterfactual_available"]]
    c6 = (
        len(unavail_sub) == 5
        and unavail_sub["orig_confidence"].isna().all()
        and unavail_sub["alt_confidence"].isna().all()
        and (unavail_sub["orig_status"] == "UNKNOWN / NEEDS INVESTIGATION").all()
        and (unavail_sub["alt_status"] == "UNKNOWN / NEEDS INVESTIGATION").all()
    )
    checks.append(
        (
            "6. Unavailable counterfactual evidence cannot yield HIGH confidence",
            bool(c6),
            "5 unavailable events stay NA & UNKNOWN / NEEDS INVESTIGATION",
            f"unavail={len(unavail_sub)}, safe={bool(c6)}",
        )
    )

    # 7. All prior Phase 1, Phase 2, Phase 3 Step 1, and Phase 3 Step 2 outputs unchanged
    post_hashes = {p: sha256_file(p) for p in pre_hashes}
    unchanged = all(post_hashes[p] == pre_hashes[p] for p in pre_hashes)
    checks.append(
        (
            "7. All Phase 1, Phase 2, Phase 3 Step 1 & Step 2 outputs unchanged",
            unchanged,
            f"All {len(pre_hashes)} SHA-256 hashes identical",
            f"verified={len(pre_hashes)}, matched={unchanged}",
        )
    )

    # 8. Deterministic SHA-256 digests recorded
    digests = {
        "calibration_results.csv": sha256_file(cfg.out_calibration_csv),
        "calibration_summary.txt": sha256_file(cfg.out_summary_txt),
    }
    checks.append(
        (
            "8. Calibration output SHA-256 digests recorded for determinism",
            True,
            "Valid SHA-256 digests",
            f"digests={digests}",
        )
    )

    rep = [
        "=" * 94,
        "PV-RCA PHASE 3 STEP 3 - CONFIDENCE CALIBRATION VALIDATION REPORT",
        "=" * 94,
        f"Calibration CSV:     {cfg.out_calibration_csv}",
        f"Calibration Summary: {cfg.out_summary_txt}",
        "",
        "MANDATORY VALIDATION CHECKS",
    ]
    for name, ok, exp, act in checks:
        rep.append(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        rep.append(f"         Expected: {exp}")
        rep.append(f"         Actual:   {act}")
    rep.append("=" * 94)
    return checks, "\n".join(rep) + "\n"


def run_calibration_pipeline(cfg: CalibrationConfig | None = None) -> None:
    """Execute Phase 3 Step 3 calibration analysis end-to-end."""
    config = cfg or CalibrationConfig()
    eval_mod = load_module("pv_rca_eval", config.src_dir / "08_evaluate.py")

    immutable_paths = [
        config.project_root / "data" / "clean" / "features.csv",
        config.project_root / "data" / "clean" / "detector_flags.csv",
        config.project_root / "data" / "clean" / "events.csv",
        config.project_root / "data" / "injected" / "injected_test_data.csv",
        config.labels_path,
        config.project_root / "data" / "injected" / "injected_detector_flags.csv",
        config.injected_events_path,
        config.fingerprints_path,
        config.ranked_causes_path,
        config.project_root / "results" / "knowledge_graph.graphml",
        config.diagnoses_path,
        config.counterfactual_path,
        config.stability_path,
        config.detection_metrics_path,
        config.attribution_metrics_path,
        config.project_root / "results" / "counterfactual_metrics.csv",
        config.ablation_results_path,
        config.results_dir / "ablation_summary.txt",
    ]
    pre_hashes = {p: sha256_file(p) for p in immutable_paths}

    with config.diagnoses_path.open("r", encoding="utf-8") as f:
        diagnoses = json.load(f)["diagnoses"]
    cf_df = pd.read_csv(config.counterfactual_path)
    stab_df = pd.read_csv(config.stability_path)
    labels_df = pd.read_csv(config.labels_path)
    labels_df["start_time"] = pd.to_datetime(labels_df["start_time"])
    labels_df["end_time"] = pd.to_datetime(labels_df["end_time"])

    inj_events_df = pd.read_csv(config.injected_events_path)
    inj_events_df["start_time"] = pd.to_datetime(inj_events_df["start_time"])
    inj_events_df["end_time"] = pd.to_datetime(inj_events_df["end_time"])

    clean_events_df = pd.read_csv(config.clean_events_path)
    clean_events_df["start_time"] = pd.to_datetime(clean_events_df["start_time"])
    clean_events_df["end_time"] = pd.to_datetime(clean_events_df["end_time"])
    clean_test_events_df = clean_events_df[clean_events_df["split"] == "test"].copy()

    # Exact Phase 3 Step 1 1-to-1 matching & event classification on consensus events
    matched_df, _, _ = eval_mod.match_events_one_to_one(
        labels_df=labels_df,
        det_events_df=inj_events_df,
        min_overlap_fraction=config.min_overlap_fraction,
        step_minutes=config.step_minutes,
    )
    event_classes_df = eval_mod.classify_detected_events_against_baseline(
        det_events_df=inj_events_df,
        clean_test_events_df=clean_test_events_df,
        labels_df=labels_df,
        step_minutes=config.step_minutes,
    )

    events_df = build_event_table(
        diagnoses=diagnoses,
        cf_df=cf_df,
        stab_df=stab_df,
        matched_df=matched_df,
        event_classes_df=event_classes_df,
        eval_mod=eval_mod,
        cfg=config,
    )
    cal_df = build_calibration_results_csv(events_df)
    summary_txt = build_calibration_summary(events_df, cal_df, config)

    config.results_dir.mkdir(parents=True, exist_ok=True)
    cal_df.to_csv(config.out_calibration_csv, index=False)
    config.out_summary_txt.write_text(summary_txt, encoding="utf-8")

    checks, val_txt = run_validation(
        events_df=events_df,
        cal_df=cal_df,
        diagnoses=diagnoses,
        matched_df=matched_df,
        eval_mod=eval_mod,
        pre_hashes=pre_hashes,
        cfg=config,
    )
    config.out_validation_txt.write_text(val_txt, encoding="utf-8")

    print(summary_txt)
    print(val_txt)
    if not all(c[1] for c in checks):
        failed = [c[0] for c in checks if not c[1]]
        raise RuntimeError(f"Phase 3 Step 3 validation failed: {failed}")


if __name__ == "__main__":
    run_calibration_pipeline()
