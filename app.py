"""PV-RCA – Diagnosis-First Interactive Research Dashboard.

Centers the user experience on Event-Level Root-Cause Diagnosis:
  1. Main Dashboard (Root-Cause Triage): Summary counts, cause distribution,
     filterable event queue, and one-click "View Diagnosis" actions.
  2. Event Diagnosis: Full 13-field inspection, explicit separation of measured
     observations vs algorithmic interpretations, maintenance action plan,
     supporting event telemetry/flag visualizations, and PDF/CSV export.
  3. Supporting Research & Evaluation Views: Data Exploration, Detector &
     Consensus Evidence, Synthetic Evaluation/Ablation/Calibration, and
     Scientific Visualizations (preserving all backend artifacts read-only).

Strictly read-only: never modifies data, thresholds, rankings, or confidence
scores, and never exposes ground-truth injection labels in diagnosis views.
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
DATA_INJ_DIR = PROJECT_ROOT / "data" / "injected"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
SRC_DIR = PROJECT_ROOT / "src"

ACCENT_RED = "#C62828"
DARK_TEXT = "#111111"
MUTED_TEXT = "#4A4A4A"
NAVY_BLUE = "#0072B2"
GREEN_TEAL = "#009E73"
AMBER = "#E69F00"
PURPLE = "#CC79A7"
SLATE = "#6C757D"

PAGES: tuple[str, ...] = (
    "Main Dashboard – Root-Cause Triage",
    "Event Diagnosis – Root Cause & Action Plan",
    "Data Exploration – Telemetry & Quality",
    "Anomaly Detection – Detectors & Consensus",
    "Evaluation, Ablation & Calibration",
    "Scientific Visualizations",
)

DETECTOR_SPECS: dict[str, dict[str, str]] = {
    "Full 2-of-4 Consensus (is_anomaly)": {
        "flag_col": "is_anomaly",
        "key": "consensus",
        "score_col": "anomaly_votes",
        "kind": "Consensus Ensemble (>= 2 of 4 detectors active)",
    },
    "Physics Residual Detector (physics_flag)": {
        "flag_col": "physics_flag",
        "key": "physics",
        "score_col": "residual_pct_injected",
        "kind": "Individual Detector (Residual % vs train 3-sigma threshold)",
    },
    "Group Peer Benchmark Detector (group_flag)": {
        "flag_col": "group_flag",
        "key": "group",
        "score_col": "group_benchmark_dc",
        "kind": "Individual Detector (Irradiance x Temp peer group benchmark)",
    },
    "Isolation Forest Detector (iforest_flag)": {
        "flag_col": "iforest_flag",
        "key": "iforest",
        "score_col": "residual_pct_injected",
        "kind": "Individual Detector (Multivariate Isolation Forest)",
    },
    "Autoencoder Detector (autoencoder_flag)": {
        "flag_col": "autoencoder_flag",
        "key": "autoencoder",
        "score_col": "autoencoder_mse",
        "kind": "Individual Detector (MLPRegressor reconstruction MSE)",
    },
}

SIGNALS_CATALOG: tuple[tuple[str, str, str], ...] = (
    ("DC Power", "dc_power", "raw plant-inverter units*"),
    ("AC Power", "ac_power", "raw plant-inverter units*"),
    ("Performance Ratio", "performance_ratio", "dimensionless"),
    ("Irradiance", "irradiance", "raw sensor units"),
    ("Module Temp", "module_temp", "deg C"),
    ("AC / DC Ratio", "ac_dc_ratio", "dimensionless"),
    ("Irr-Power Consistency", "irr_power_consistency", "residual %"),
)

MAINTENANCE_DETAILS: dict[str, dict[str, str]] = {
    "Grid_Curtailment": {
        "inspect": "Active power curtailment setpoints, grid export caps, and SCADA dispatch logs during the event window.",
        "signal_component": "Inverter AC output cap and AC/DC conversion ratio (ac_power, ac_dc_ratio) with unaffected DC generation.",
        "verification": "Cross-check utility dispatch commands against unaffected DC power and verify normal AC/DC recovery once limits lift.",
        "localization": "Component localized to inverter AC curtailment behavior on {inverter_id}; upstream grid/feeder relay hardware is not sub-localized.",
    },
    "Partial_Shading": {
        "inspect": "PV strings connected to {inverter_id} for temporary shadows (trees, nearby structures, soiling patches, or inter-row shading).",
        "signal_component": "Coupled DC/AC deficit (dc_power, ac_power) with negative irradiance-power residual and preserved AC/DC ratio.",
        "verification": "Perform visual or drone inspection around {time_of_day} on strings wired to {inverter_id} and confirm expected power recovery.",
        "localization": "Event isolated to inverter {inverter_id}; individual shaded string or module within the array is NOT localized.",
    },
    "Inverter_Fault": {
        "inspect": "Inverter {inverter_id} internal error registers, DC/AC trip history, thermal derating logs, and DC breaker status.",
        "signal_component": "Conversion stage ratio (ac_dc_ratio) and/or zero-DC inverter trip behavior across the window.",
        "verification": "Retrieve OEM inverter event codes for [start_time, end_time], inspect protection trips, and run a controlled restart check.",
        "localization": "Isolated to inverter ID {inverter_id}; internal power-stage board or IGBT sub-component is NOT localized.",
    },
    "Sensor_Fault": {
        "inspect": "Plant 1 meteorological station irradiance pyranometer and module temperature sensor wiring, calibration, and cleanliness.",
        "signal_component": "Measured irradiation and module_temp diverging sharply from actual inverter DC/AC generation consistency.",
        "verification": "Compare the shared irradiance sensor against a clean reference pyranometer or clear-sky curve and recalibrate if drifted.",
        "localization": "Telemetry shares a single Plant 1 weather sensor; anomalous response reflects irradiance-model mismatch, not localized string hardware.",
    },
    "String_Module_Degradation": {
        "inspect": "Array wiring, MC4 connectors, module hotspots, and open-circuit/short-circuit voltage deviations on {inverter_id}.",
        "signal_component": "Persistent negative DC power and performance ratio while inverter AC/DC efficiency stays near clean baseline.",
        "verification": "Conduct portable I-V curve testing and thermal imaging on strings feeding {inverter_id} under stable irradiance.",
        "localization": "Isolated to inverter {inverter_id}; individual degraded string or module is NOT localized by inverter-level telemetry.",
    },
    "Soiling": {
        "inspect": "PV module glass surfaces connected to {inverter_id} for dust, particulate fouling, or bird droppings.",
        "signal_component": "Sustained moderate DC/AC reduction with steady irradiance and preserved AC/DC conversion efficiency.",
        "verification": "Visually check array soiling accumulation and record Performance Ratio recovery before vs after cleaning.",
        "localization": "Isolated to inverter {inverter_id}; exact soiled module table/row is NOT localized.",
    },
    "Environmental_Transient": {
        "inspect": "Local cloud transient logs and fast weather ramp behavior coinciding with {start_time} to {end_time}.",
        "signal_component": "Rapid irradiance/module_temp variation paired with in-event residual recovery.",
        "verification": "Monitor clear-sky intervals over the next 24–48 hours on {inverter_id} to verify whether power deficits recur.",
        "localization": "Transient environmental effect; no faulty physical PV hardware component has been localized.",
    },
    "UNKNOWN": {
        "inspect": "Field inverter logs, DC string combiners, and shared pyranometer measurements across {start_time} to {end_time}.",
        "signal_component": "Conflicting, tied, or unavailable counterfactual signals on {inverter_id} preventing reliable automated attribution.",
        "verification": "Execute manual engineering review of raw telemetry, inverter fault codes, and on-site string measurements before dispatching repairs.",
        "localization": "Root component NOT localized due to insufficient, unexplained, or ambiguous diagnostic evidence.",
    },
}


# ---------------------------------------------------------------------------
# Read-only cached data loaders
# ---------------------------------------------------------------------------


def _require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Required pipeline output missing: {path}")
    return path


@st.cache_data(show_spinner=False)
def load_csv_cached(
    path_str: str,
    usecols: tuple[str, ...] | None = None,
    parse_dates: tuple[str, ...] = (),
) -> pd.DataFrame:
    path = _require_file(Path(path_str))
    df = pd.read_csv(path, usecols=list(usecols) if usecols else None)
    for col in parse_dates:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col])
    return df


@st.cache_data(show_spinner=False)
def load_diagnoses_cached(path_str: str) -> dict[str, Any]:
    path = _require_file(Path(path_str))
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_text_cached(path_str: str) -> str:
    path = _require_file(Path(path_str))
    return path.read_text(encoding="utf-8")


@st.cache_data(show_spinner=False)
def load_raw_preview_cached(path_str: str, nrows: int = 200) -> tuple[pd.DataFrame, int]:
    """Read raw CSV header/preview and line count without mutating source files."""
    path = _require_file(Path(path_str))
    df_head = pd.read_csv(path, nrows=nrows)
    with path.open("rb") as f:
        n_rows = max(sum(1 for _ in f) - 1, 0)
    return df_head, n_rows


@st.cache_data(show_spinner=False)
def load_detector_events_cached(
    flag_col: str, inj_flags_path: str, inj_events_path: str
) -> pd.DataFrame:
    """Reconstruct read-only events for any detector using 03_detect.group_anomaly_events."""
    if flag_col == "is_anomaly":
        return load_csv_cached(inj_events_path, parse_dates=("start_time", "end_time"))

    detect_path = _require_file(SRC_DIR / "03_detect.py")
    spec = importlib.util.spec_from_file_location("pv_rca_detect_ui", detect_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {detect_path}")
    det_mod = importlib.util.module_from_spec(spec)
    sys.modules["pv_rca_detect_ui"] = det_mod
    spec.loader.exec_module(det_mod)

    work = load_csv_cached(
        inj_flags_path,
        usecols=(
            "timestamp",
            "inverter_id",
            "split",
            "dt_minutes",
            "residual_pct_injected",
            "power_loss_injected",
            "is_valid_physics_injected",
            flag_col,
        ),
        parse_dates=("timestamp",),
    ).copy()
    work["residual_pct"] = work["residual_pct_injected"]
    work["power_loss"] = work["power_loss_injected"]
    work["is_valid_physics"] = work["is_valid_physics_injected"].astype(bool)
    work["is_anomaly"] = work[flag_col].astype("boolean").fillna(False).astype(bool)
    return det_mod.group_anomaly_events(work, det_mod.DetectionConfig())


# ---------------------------------------------------------------------------
# Presentation logic & label-free helpers (never alter backend calculations)
# ---------------------------------------------------------------------------


def derive_presentation_status(
    diag: dict[str, Any], cf_row: pd.Series
) -> tuple[str, str]:
    """Map existing backend fields into UI presentation status without altering scientific calculations.

    Returns:
      (presentation_status, rationale) where presentation_status is one of:
      'DIAGNOSED', 'NEEDS INVESTIGATION', 'UNKNOWN'.
    """
    cf_avail = bool(cf_row["counterfactual_available"])
    orig_conf = diag.get("confidence_score")
    ef = diag.get("explained_fraction")
    margin = float(diag.get("normalized_ranking_margin", 0.0))
    sci_status = str(diag.get("final_status", "UNKNOWN / NEEDS INVESTIGATION"))

    if (not cf_avail) or (orig_conf is None) or (ef is None):
        return (
            "UNKNOWN",
            f"Counterfactual/confidence evidence unavailable ({cf_row['counterfactual_validation_status']}).",
        )
    if float(ef) < 0.30:
        return (
            "UNKNOWN",
            f"Counterfactual explained fraction ({float(ef):.4f} < 0.30) indicates insufficient causal explanation.",
        )
    if sci_status == "UNKNOWN / NEEDS INVESTIGATION" and margin > 0.05:
        return (
            "UNKNOWN",
            f"Scientific confidence ({float(orig_conf):.4f} < 0.40) and perturbation instability yield insufficient support.",
        )
    if sci_status == "HIGH" and margin > 0.05:
        return (
            "DIAGNOSED",
            f"Leading candidate clearly separates from Top-2 (margin={margin:.4f}) with HIGH scientific confidence ({float(orig_conf):.4f}).",
        )
    return (
        "NEEDS INVESTIGATION",
        f"Multiple causes remain plausible or ranking separation is tight (Top-1 margin={margin:.4f}, scientific status={sci_status}).",
    )


def classify_cf_evidence_type(cf_status: str, cf_avail: bool) -> str:
    if not cf_avail:
        return "Unavailable"
    if "CIRCULAR" in cf_status and "NON_CIRCULAR" not in cf_status:
        return "Circular Consistency-Only"
    if cf_status == "VALID_NON_CIRCULAR_UNEXPLAINED_DC_TRIP":
        return "Independent (Unexplained DC Trip)"
    return "Independent"


def build_event_master_table() -> pd.DataFrame:
    """Build label-free event diagnosis master table from backend outputs (no test_set_labels read)."""
    diagnoses = load_diagnoses_cached(str(RESULTS_DIR / "diagnoses.json"))["diagnoses"]
    cf_df = load_csv_cached(str(RESULTS_DIR / "counterfactual_results.csv"))
    cal_df = load_csv_cached(str(RESULTS_DIR / "calibration_results.csv"))
    fp_df = load_csv_cached(str(RESULTS_DIR / "fingerprints.csv"))

    ev_audit = cal_df[cal_df["record_type"] == "event_audit"].set_index("event_id")
    cf_idx = cf_df.set_index("event_id")
    fp_idx = fp_df.set_index("event_id")

    rows: list[dict[str, Any]] = []
    for diag in diagnoses:
        eid = str(diag["event_id"])
        cf_r = cf_idx.loc[eid]
        aud_r = ev_audit.loc[eid]
        fp_r = fp_idx.loc[eid]
        pres_status, pres_reason = derive_presentation_status(diag, cf_r)
        cf_type = classify_cf_evidence_type(
            str(cf_r["counterfactual_validation_status"]),
            bool(cf_r["counterfactual_available"]),
        )
        tw = diag["time_window"]
        cands = diag["candidate_causes"]
        gr_avail = any(bool(c.get("granger_available", False)) for c in cands)
        top1_entry = cands[0]
        rows.append(
            {
                "event_id": eid,
                "start_time": pd.Timestamp(tw["start_time"]),
                "end_time": pd.Timestamp(tw["end_time"]),
                "date": pd.Timestamp(tw["start_time"]).date(),
                "duration_minutes": float(tw["duration_minutes"]),
                "time_of_day": str(tw["time_of_day"]),
                "event_shape": str(tw["event_shape"]),
                "inverter_id": str(diag["inverter_id"]),
                "top1_cause": str(diag["top1_cause"]),
                "top2_cause": str(diag["top2_cause"]),
                "top3_cause": str(diag["top3_cause"]),
                "top1_score": float(diag["top1_score"]),
                "top2_score": float(diag["top2_score"]),
                "signature_score": float(top1_entry["signature_score"]),
                "granger_evidence": top1_entry.get("granger_evidence"),
                "granger_available": bool(top1_entry.get("granger_available", False)),
                "any_granger_tested": gr_avail,
                "ranking_stability": float(diag["ranking_stability"]),
                "explained_fraction": diag.get("explained_fraction"),
                "normalized_margin": float(diag["normalized_ranking_margin"]),
                "cf_status": str(cf_r["counterfactual_validation_status"]),
                "cf_evidence_type": cf_type,
                "cf_available": bool(cf_r["counterfactual_available"]),
                "orig_confidence": diag.get("confidence_score"),
                "alt_confidence": None if pd.isna(aud_r["alt_confidence"]) else float(aud_r["alt_confidence"]),
                "confidence_classification": str(diag["final_status"]),
                "alt_classification": str(aud_r["alt_status"]),
                "diagnosis_status": pres_status,
                "diagnosis_status_reason": pres_reason,
                "recommended_action": str(diag["recommended_action"]),
                "cause_specific_action": str(diag["top1_cause_specific_recommendation"]),
                "signal_deviation_order": str(fp_r["signal_deviation_order"]),
                "residual_pct_mean": float(fp_r["irr_power_consistency_mean"]),
            }
        )
    return pd.DataFrame(rows)


def navigate_to_diagnosis(event_id: str) -> None:
    """Switch active page to Event Diagnosis and focus selected event."""
    st.session_state["selected_event_id"] = event_id
    st.session_state["active_page"] = PAGES[1]


# ---------------------------------------------------------------------------
# Styling & formatting helpers
# ---------------------------------------------------------------------------


def apply_scientific_theme() -> None:
    st.set_page_config(
        page_title="PV-RCA – Event Root-Cause Diagnosis",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.85,
            "axes.grid": True,
            "grid.color": "#E6E6E6",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.size": 9.0,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelcolor": DARK_TEXT,
            "xtick.color": "#222222",
            "ytick.color": "#222222",
        }
    )
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: #FFFFFF;
            color: {DARK_TEXT};
        }}
        section[data-testid="stSidebar"] {{
            background-color: #F8F9FA;
            border-right: 1px solid #E2E5E9;
        }}
        .pv-header {{
            border-left: 5px solid {ACCENT_RED};
            padding: 0.35rem 0 0.35rem 1rem;
            margin-bottom: 0.9rem;
        }}
        .pv-title {{
            font-size: 1.50rem;
            font-weight: 700;
            color: {DARK_TEXT};
            margin: 0;
            line-height: 1.25;
        }}
        .pv-subtitle {{
            font-size: 0.94rem;
            color: {MUTED_TEXT};
            margin: 0.2rem 0 0 0;
        }}
        .pv-card {{
            background: #FFFFFF;
            border: 1px solid #DCE0E5;
            border-top: 3px solid {ACCENT_RED};
            border-radius: 6px;
            padding: 0.72rem 0.9rem;
            margin-bottom: 0.5rem;
            min-height: 118px;
        }}
        div.stButton > button {{
            white-space: nowrap !important;
        }}
        .pv-hero {{
            background: #FAFAFC;
            border: 1px solid #D3D9E2;
            border-left: 6px solid {ACCENT_RED};
            border-radius: 6px;
            padding: 0.9rem 1.15rem;
            margin-bottom: 0.9rem;
        }}
        .pv-kpi-label {{
            font-size: 0.76rem;
            font-weight: 700;
            color: {MUTED_TEXT};
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }}
        .pv-kpi-val {{
            font-size: 1.38rem;
            font-weight: 700;
            color: {DARK_TEXT};
            margin-top: 0.12rem;
        }}
        .pv-kpi-sub {{
            font-size: 0.78rem;
            color: #555555;
            margin-top: 0.12rem;
        }}
        .pv-warn-box {{
            background: #FFF5F5;
            border: 1px solid #E5A0A0;
            border-left: 5px solid {ACCENT_RED};
            border-radius: 4px;
            padding: 0.65rem 0.95rem;
            color: #3A1010;
            font-size: 0.88rem;
            margin: 0.5rem 0 0.85rem 0;
        }}
        .pv-badge {{
            display: inline-block;
            padding: 0.14rem 0.52rem;
            border-radius: 4px;
            font-weight: 700;
            font-size: 0.80rem;
        }}
        .badge-high {{ background: #E6F4EA; color: #137333; border: 1px solid #9BD3AC; }}
        .badge-med  {{ background: #FEF7E0; color: #8A5A00; border: 1px solid #F0D078; }}
        .badge-unk  {{ background: #FCE8E6; color: {ACCENT_RED}; border: 1px solid #E5A0A0; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(col, label: str, value: str, sub: str = "") -> None:
    col.markdown(
        f"""
        <div class="pv-card">
          <div class="pv-kpi-label">{label}</div>
          <div class="pv-kpi-val">{value}</div>
          <div class="pv-kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def badge_html(label: str) -> str:
    if label in ("DIAGNOSED", "HIGH"):
        cls = "badge-high"
    elif label in ("NEEDS INVESTIGATION", "MEDIUM"):
        cls = "badge-med"
    else:
        cls = "badge-unk"
    return f'<span class="pv-badge {cls}">{label}</span>'


def fmt_val(val: Any, digits: int = 4) -> str:
    if val is None or pd.isna(val):
        return "NA"
    if isinstance(val, (int, np.integer)):
        return f"{int(val)}"
    return f"{float(val):.{digits}f}"


def _show_missing_error(exc: Exception) -> None:
    st.error(
        f"Data loading error: {exc}\n\nRun `python run_all.py` from `pv_rca/` to generate required outputs."
    )


def build_signal_fingerprint_table(fp_row: pd.Series) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for label, prefix, unit in SIGNALS_CATALOG:
        onset_v = fp_row.get(f"{prefix}_onset_time", np.nan)
        rows.append(
            {
                "Signal": label,
                "Unit": unit,
                "Clean Baseline Mean": fp_row.get(f"{prefix}_baseline_mean", np.nan),
                "Event Mean": fp_row.get(f"{prefix}_mean", np.nan),
                "Event Min": fp_row.get(f"{prefix}_min", np.nan),
                "Event Max": fp_row.get(f"{prefix}_max", np.nan),
                "Abs Deviation": fp_row.get(f"{prefix}_abs_dev", np.nan),
                "% Deviation": fp_row.get(f"{prefix}_pct_dev", np.nan),
                "Direction": str(fp_row.get(f"{prefix}_direction", "NA")),
                "Onset Time": str(onset_v) if pd.notna(onset_v) else "NA",
            }
        )
    return pd.DataFrame(rows)


def generate_event_csv_bytes(
    diag: dict[str, Any],
    ev_row: pd.Series,
    ev_ranks: pd.DataFrame,
    fp_row: pd.Series,
    cf_row: pd.Series,
) -> bytes:
    """Export complete single-event diagnosis & evidence as flat CSV bytes."""
    tw = diag["time_window"]
    alt_str = "; ".join(
        f"#{int(r['rank'])} {r['cause']} ({float(r['final_score']):.4f})"
        for _, r in ev_ranks[ev_ranks["rank"] >= 2].iterrows()
    )
    sig_str = "; ".join(
        f"{lbl}: {fmt_val(fp_row.get(f'{pfx}_pct_dev'), 2)}% ({fp_row.get(f'{pfx}_direction', 'NA')})"
        for lbl, pfx, _ in SIGNALS_CATALOG
    )
    record = {
        "event_id": diag["event_id"],
        "start_time": tw["start_time"],
        "end_time": tw["end_time"],
        "duration_minutes": tw["duration_minutes"],
        "time_of_day": tw["time_of_day"],
        "event_shape": tw["event_shape"],
        "affected_inverter_id": diag["inverter_id"],
        "sub_inverter_component_localized": "False (inverter-level telemetry only)",
        "presentation_diagnosis_status": ev_row["diagnosis_status"],
        "most_likely_root_cause": diag["top1_cause"],
        "top1_final_score": diag["top1_score"],
        "alternative_root_causes": alt_str,
        "signature_score": ev_row["signature_score"],
        "granger_available": ev_row["granger_available"],
        "granger_evidence": "NA" if pd.isna(ev_row["granger_evidence"]) else ev_row["granger_evidence"],
        "counterfactual_evidence_type": ev_row["cf_evidence_type"],
        "counterfactual_status": cf_row["counterfactual_validation_status"],
        "explained_fraction": "NA" if diag["explained_fraction"] is None else diag["explained_fraction"],
        "original_confidence_index_non_prob": "NA" if diag["confidence_score"] is None else diag["confidence_score"],
        "circular_aware_alt_confidence_index": "NA" if pd.isna(ev_row["alt_confidence"]) else ev_row["alt_confidence"],
        "confidence_classification": diag["final_status"],
        "alt_confidence_classification": ev_row["alt_classification"],
        "recommended_maintenance_action": diag["recommended_action"],
        "cause_specific_recommendation": diag["top1_cause_specific_recommendation"],
        "signal_deviations_summary": sig_str,
        "onset_order": fp_row["signal_deviation_order"],
        "energy_loss_units_verified": diag["energy_loss"]["units_verified"],
    }
    return pd.DataFrame([record]).to_csv(index=False).encode("utf-8")


def generate_event_pdf_bytes(
    diag: dict[str, Any],
    ev_row: pd.Series,
    ev_ranks: pd.DataFrame,
    fp_row: pd.Series,
    cf_row: pd.Series,
    maint_plan: dict[str, str],
) -> bytes:
    """Render a clean structured single-event diagnosis report PDF via Matplotlib PdfPages."""
    buf = io.BytesIO()
    tw = diag["time_window"]
    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
        ax = fig.add_axes([0.06, 0.05, 0.88, 0.90])
        ax.axis("off")

        lines: list[tuple[str, float, str, str]] = [
            (f"PV-RCA EVENT DIAGNOSIS REPORT: {diag['event_id']}", 14.0, "bold", ACCENT_RED),
            ("Uncertainty-Aware Root-Cause Attribution of Anomalous Solar PV Power Events", 9.2, "normal", MUTED_TEXT),
            ("_" * 96, 8.5, "normal", "#B0BEC5"),
            ("1. EVENT IDENTIFICATION & SUMMARY", 10.5, "bold", NAVY_BLUE),
            (f"  Event ID: {diag['event_id']}    |    Affected Inverter: {diag['inverter_id']} (sub-component NOT localized)", 9.0, "normal", DARK_TEXT),
            (f"  Window: {tw['start_time']} to {tw['end_time']}    |    Duration: {tw['duration_minutes']:.0f} min ({tw['time_of_day']}, shape={tw['event_shape']})", 9.0, "normal", DARK_TEXT),
            (f"  Presentation Status: {ev_row['diagnosis_status']}    |    Scientific Confidence Class: {diag['final_status']} (Alt: {ev_row['alt_classification']})", 9.0, "bold", DARK_TEXT),
            ("", 6.0, "normal", DARK_TEXT),
            ("2. ROOT-CAUSE RANKING & EVIDENCE SCORES (Heuristic indices on [0,1]; NOT probabilities)", 10.5, "bold", NAVY_BLUE),
            (f"  Most Likely Cause: {diag['top1_cause']} (Final Score = {diag['top1_score']:.4f}, Signature = {ev_row['signature_score']:.4f})", 9.2, "bold", DARK_TEXT),
            (f"  Granger Evidence: avail={ev_row['granger_available']}, score={fmt_val(ev_row['granger_evidence'])} (predictive precedence only, not causal proof)", 8.8, "normal", DARK_TEXT),
            (f"  Counterfactual Evidence: {ev_row['cf_evidence_type']} [{cf_row['counterfactual_validation_status']}], Explained Fraction = {fmt_val(diag['explained_fraction'])}", 8.8, "normal", DARK_TEXT),
            (f"  Original Confidence: {fmt_val(diag['confidence_score'])}    |    Circular-Aware Alt Confidence: {fmt_val(ev_row['alt_confidence'])}    |    Stability: {diag['ranking_stability']:.2f}", 8.8, "normal", DARK_TEXT),
            ("  Alternative Candidate Rankings:", 9.0, "bold", DARK_TEXT),
        ]
        for _, r in ev_ranks[ev_ranks["rank"] >= 2].iterrows():
            lines.append(
                (f"    #{int(r['rank'])} {r['cause']:<26s} final={float(r['final_score']):.4f}  sig={float(r['signature_score']):.4f}  granger={fmt_val(r['granger_evidence'])}", 8.3, "normal", DARK_TEXT)
            )
        lines.extend([
            ("", 6.0, "normal", DARK_TEXT),
            ("3. MEASURED OBSERVATIONS (FINGERPRINT VS CLEAN TRAINING BASELINE)", 10.5, "bold", NAVY_BLUE),
            (f"  Onset Order: {fp_row['signal_deviation_order']}", 8.6, "normal", DARK_TEXT),
        ])
        for lbl, pfx, _ in SIGNALS_CATALOG:
            lines.append(
                (f"    {lbl:<22s}: base={fmt_val(fp_row.get(f'{pfx}_baseline_mean'),2):>8s} | event={fmt_val(fp_row.get(f'{pfx}_mean'),2):>8s} | dev={fmt_val(fp_row.get(f'{pfx}_pct_dev'),2):>7s}% ({fp_row.get(f'{pfx}_direction','NA')})", 8.2, "normal", DARK_TEXT)
            )
        lines.extend([
            ("", 6.0, "normal", DARK_TEXT),
            ("4. RECOMMENDED MAINTENANCE ACTION PLAN", 10.5, "bold", NAVY_BLUE),
            (f"  Selected Action: {diag['recommended_action']}", 9.2, "bold", ACCENT_RED),
        ])
        for key, lbl in (
            ("inspect", "What to inspect"),
            ("signal_component", "Component/Signal"),
            ("verification", "Verification procedure"),
            ("localization", "Localization note"),
        ):
            wrapped = textwrap.wrap(f"{lbl}: {maint_plan[key]}", width=95)
            for w_ln in wrapped:
                lines.append((f"  {w_ln}", 8.4, "normal", DARK_TEXT))
        lines.extend([
            ("", 6.0, "normal", DARK_TEXT),
            ("SCIENTIFIC NOTICE: Outputs come strictly from label-free Phase 1-2 artifacts; energy units remain", 7.8, "normal", MUTED_TEXT),
            ("UNVERIFIED_POWER_HOUR; synthetic benchmark coverage is 11/70 (15.7%) and not a claim of real-world field accuracy.", 7.8, "normal", MUTED_TEXT),
        ])

        y = 0.98
        for txt, fs, wt, col in lines:
            ax.text(0.01, y, txt, fontsize=fs, fontweight=wt, color=col, family="DejaVu Sans Mono" if txt.startswith("    ") else "DejaVu Sans", va="top")
            y -= 0.023 if fs >= 10 else (0.019 if fs >= 8.5 else 0.0165)

        pdf.savefig(fig)
        plt.close(fig)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Page 1: MAIN DASHBOARD (ROOT-CAUSE TRIAGE)
# ---------------------------------------------------------------------------


def render_page1_main_dashboard() -> None:
    st.subheader("Main Dashboard – Event-Level Root-Cause Triage")
    st.caption(
        "Immediate operational summary: what happened in Plant 1, what most likely caused each anomalous event, "
        "how reliable the evidence is, and which maintenance action is recommended next."
    )
    try:
        ev_df = build_event_master_table()
    except Exception as exc:
        _show_missing_error(exc)
        return

    n_total = len(ev_df)
    n_diagnosed = int((ev_df["diagnosis_status"] == "DIAGNOSED").sum())
    n_invest = int((ev_df["diagnosis_status"] == "NEEDS INVESTIGATION").sum())
    n_unknown = int((ev_df["diagnosis_status"] == "UNKNOWN").sum())
    n_unavail_cf = int((~ev_df["cf_available"]).sum())
    n_circ = int((ev_df["cf_evidence_type"] == "Circular Consistency-Only").sum())

    # 1. Required Landing KPIs
    k1, k2, k3, k4 = st.columns(4)
    render_kpi_card(
        k1,
        "Total Detected Events",
        f"{n_total}",
        "2-of-4 consensus test events (label-free)",
    )
    render_kpi_card(
        k2,
        "Events With Diagnosis (DIAGNOSED)",
        f"{n_diagnosed}",
        "HIGH scientific conf. + clear Top-1 > Top-2",
    )
    render_kpi_card(
        k3,
        "Events Requiring Investigation",
        f"{n_invest}",
        "NEEDS INVESTIGATION (tied or MEDIUM support)",
    )
    render_kpi_card(
        k4,
        "Unavailable / Insufficient Evidence",
        f"{n_unknown}",
        f"UNKNOWN ({n_unavail_cf} unavailable CF, {n_unknown - n_unavail_cf} unexplained/low)",
    )

    st.markdown(
        f"""
        <div class="pv-warn-box">
          <strong>Evidence &amp; Evaluation Integrity Note:</strong> All 32 diagnoses are produced strictly without ground-truth fault labels.
          Counterfactual validation comprises <strong>18 independent AC/DC restorations</strong> (10 unexplained/DC-trip &amp; 8 explained),
          <strong>{n_circ} mathematically circular DC/sensor consistency checks</strong>, and <strong>{n_unavail_cf} unavailable restorations</strong>.
          Synthetic benchmark coverage under frozen thresholds is <strong>15.7% (11/70)</strong> (five fault classes had 0/10 matched detections and remain <code>NA</code>; real-world field accuracy is not claimed).
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Root-Cause Category Distribution + Recent Detected Events Queue
    col_dist, col_recent = st.columns([1.05, 1.35])

    with col_dist:
        st.markdown("**Root-Cause Category Distribution by Diagnosis Status (32 Events)**")
        causes_order = ev_df["top1_cause"].value_counts().index.tolist()
        piv = (
            pd.crosstab(ev_df["top1_cause"], ev_df["diagnosis_status"])
            .reindex(index=causes_order, columns=["DIAGNOSED", "NEEDS INVESTIGATION", "UNKNOWN"], fill_value=0)
        )
        fig, ax = plt.subplots(figsize=(6.8, 3.9))
        y_pos = np.arange(len(piv))
        c_diag = piv["DIAGNOSED"].values
        c_inv = piv["NEEDS INVESTIGATION"].values
        c_unk = piv["UNKNOWN"].values
        ax.barh(y_pos, c_diag, color=GREEN_TEAL, edgecolor="#1A1A1A", linewidth=0.5, label="DIAGNOSED")
        ax.barh(y_pos, c_inv, left=c_diag, color=AMBER, edgecolor="#1A1A1A", linewidth=0.5, label="NEEDS INVESTIGATION")
        ax.barh(y_pos, c_unk, left=c_diag + c_inv, color=ACCENT_RED, edgecolor="#1A1A1A", linewidth=0.5, label="UNKNOWN")
        for idx_y, tot in enumerate(c_diag + c_inv + c_unk):
            ax.text(tot + 0.18, idx_y, f"{int(tot)}", va="center", fontsize=8.5, fontweight="bold")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(piv.index.tolist())
        ax.invert_yaxis()
        ax.set_xlim(0, max(int((c_diag + c_inv + c_unk).max()) + 2, 5))
        ax.set_xlabel("Detected Event Count")
        ax.set_title("Top-1 Ranked Root Causes Across 32 Consensus Events", loc="left")
        ax.legend(loc="lower right", fontsize=7.8)
        fig.subplots_adjust(left=0.33, right=0.95, top=0.90, bottom=0.14)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with col_recent:
        st.markdown("**Recent Detected Events (Click `View Diagnosis` to Inspect)**")
        recent_df = ev_df.sort_values("start_time", ascending=False).head(8)
        for _, r in recent_df.iterrows():
            c_info, c_btn = st.columns([3.7, 1.35])
            c_info.markdown(
                f"**`{r['event_id']}`** (`{r['inverter_id']}`) — {r['start_time'].strftime('%Y-%m-%d %H:%M')} "
                f"({r['duration_minutes']:.0f}m) | **{r['top1_cause']}** (`{r['top1_score']:.3f}`) "
                f"{badge_html(r['diagnosis_status'])}  \n"
                f"<span style='font-size:0.82rem;color:#444444;'>Next action: {r['recommended_action']}</span>",
                unsafe_allow_html=True,
            )
            c_btn.button(
                "View Diagnosis",
                key=f"recent_btn_{r['event_id']}",
                on_click=navigate_to_diagnosis,
                args=(r["event_id"],),
                use_container_width=True,
            )

    st.divider()

    # 3. Full Event History Table with Multi-Filters + Clickable View Diagnosis & CSV Export
    st.markdown("**All Detected Events & Searchable History (`32` Consensus Events)**")
    f1, f2, f3, f4, f5 = st.columns(5)

    cause_opts = ["All Causes"] + sorted(ev_df["top1_cause"].unique().tolist())
    sel_cause = f1.selectbox("Root Cause", options=cause_opts)

    min_d, max_d = ev_df["date"].min(), ev_df["date"].max()
    date_rng = f2.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d, key="main_date_filter")
    if isinstance(date_rng, tuple) and len(date_rng) == 2:
        d_start, d_end = date_rng
    else:
        d_start, d_end = min_d, max_d

    inv_opts = ["All Inverters"] + sorted(ev_df["inverter_id"].unique().tolist())
    sel_inv = f3.selectbox("Inverter", options=inv_opts)

    conf_opts = ["All Classifications"] + sorted(ev_df["confidence_classification"].unique().tolist())
    sel_conf = f4.selectbox("Confidence Classification", options=conf_opts)

    status_opts = ["All Statuses", "DIAGNOSED", "NEEDS INVESTIGATION", "UNKNOWN"]
    sel_stat = f5.selectbox("Diagnosis Status", options=status_opts)

    filt = (ev_df["date"] >= d_start) & (ev_df["date"] <= d_end)
    if sel_cause != "All Causes":
        filt &= ev_df["top1_cause"] == sel_cause
    if sel_inv != "All Inverters":
        filt &= ev_df["inverter_id"] == sel_inv
    if sel_conf != "All Classifications":
        filt &= ev_df["confidence_classification"] == sel_conf
    if sel_stat != "All Statuses":
        filt &= ev_df["diagnosis_status"] == sel_stat

    view = ev_df[filt].sort_values("event_id").copy()
    st.caption(f"Showing **{len(view)}** of **{n_total}** detected events matching current filters.")

    # Download filtered history table
    export_cols = [
        "event_id",
        "start_time",
        "end_time",
        "duration_minutes",
        "inverter_id",
        "diagnosis_status",
        "top1_cause",
        "top1_score",
        "top2_cause",
        "signature_score",
        "granger_available",
        "granger_evidence",
        "cf_evidence_type",
        "explained_fraction",
        "orig_confidence",
        "alt_confidence",
        "confidence_classification",
        "recommended_action",
    ]
    st.download_button(
        "Export Filtered Event History (CSV)",
        data=view[export_cols].to_csv(index=False).encode("utf-8"),
        file_name="pv_rca_event_history_filtered.csv",
        mime="text/csv",
    )

    if view.empty:
        st.info("No events match the selected filters.")
        return

    # Compact interactive table with per-event View Diagnosis action (no mid-word wrapping)
    for _, row in view.iterrows():
        with st.container(border=True):
            cols = st.columns([2.2, 2.2, 1.55, 2.15, 1.35])
            cols[0].markdown(
                f"**`{row['event_id']}`** · `{row['inverter_id']}`  \n"
                f"<span style='font-size:0.82rem;color:#444444;'>{row['start_time'].strftime('%Y-%m-%d %H:%M')} → {row['end_time'].strftime('%H:%M')} ({row['duration_minutes']:.0f}m)</span>",
                unsafe_allow_html=True,
            )
            cols[1].markdown(
                f"**{row['top1_cause']}** (`{row['top1_score']:.3f}`)  \n"
                f"<span style='font-size:0.80rem;color:#444444;'>Alt #2: {row['top2_cause']} ({row['top2_score']:.3f})</span>",
                unsafe_allow_html=True,
            )
            cols[2].markdown(
                f"{badge_html(row['diagnosis_status'])}  \n"
                f"<span style='font-size:0.78rem;color:#444444;'>{row['cf_evidence_type']}</span>",
                unsafe_allow_html=True,
            )
            cols[3].markdown(
                f"Orig: `{fmt_val(row['orig_confidence'], 3)}` | Alt: `{fmt_val(row['alt_confidence'], 3)}`  \n"
                f"<span style='font-size:0.80rem;color:#444444;'>{row['recommended_action']}</span>",
                unsafe_allow_html=True,
            )
            cols[4].button(
                "View Diagnosis",
                key=f"hist_btn_{row['event_id']}",
                on_click=navigate_to_diagnosis,
                args=(row["event_id"],),
                use_container_width=True,
            )


# ---------------------------------------------------------------------------
# Page 2: EVENT DIAGNOSIS PAGE (PRIMARY DEEP-DIVE WORKSPACE)
# ---------------------------------------------------------------------------


def _render_event_evidence_plots(
    selected_event_id: str,
    diag: dict[str, Any],
    fp_row: pd.Series,
    ev_ranks: pd.DataFrame,
) -> None:
    """Supportive per-event telemetry, flags & fingerprint deviation plots (Section 6)."""
    tw = diag["time_window"]
    st_t = pd.Timestamp(tw["start_time"])
    et_t = pd.Timestamp(tw["end_time"])
    inv_id = str(diag["inverter_id"])

    inj_flags = load_csv_cached(
        str(DATA_INJ_DIR / "injected_detector_flags.csv"),
        usecols=(
            "timestamp",
            "inverter_id",
            "dc_power_injected",
            "ac_power_injected",
            "expected_dc_injected",
            "irradiation_injected",
            "module_temp",
            "physics_flag",
            "group_flag",
            "iforest_flag",
            "autoencoder_flag",
            "anomaly_votes",
            "is_anomaly",
        ),
        parse_dates=("timestamp",),
    )

    win_df = inj_flags[
        (inj_flags["inverter_id"] == inv_id)
        & (inj_flags["timestamp"] >= st_t - pd.Timedelta(hours=2))
        & (inj_flags["timestamp"] <= et_t + pd.Timedelta(hours=2))
    ].sort_values("timestamp")

    st.markdown("### 4. Supporting Evidence Visualizations")
    st.caption(
        "Time-series graphs below provide supporting physical context (`[start - 2h, end + 2h]`) alongside the event diagnosis."
    )

    if not win_df.empty:
        col_ts, col_fp = st.columns([1.35, 1.0])
        with col_ts:
            fig, axes = plt.subplots(
                3, 1, figsize=(8.8, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0, 0.9], "hspace": 0.30}
            )
            # Subplot 1: AC, DC & Expected Power
            axes[0].axvspan(st_t, et_t + pd.Timedelta(minutes=15), color=ACCENT_RED, alpha=0.13, label="Event Window")
            axes[0].plot(win_df["timestamp"], win_df["expected_dc_injected"], color="#444444", linestyle="--", linewidth=1.2, label="Expected DC*")
            axes[0].plot(win_df["timestamp"], win_df["dc_power_injected"], color=NAVY_BLUE, linewidth=1.4, label="Observed DC*")
            axes[0].plot(win_df["timestamp"], win_df["ac_power_injected"], color=ACCENT_RED, linewidth=1.4, label="Observed AC*")
            axes[0].set_ylabel("Power\n[raw units*]")
            axes[0].set_title(f"{selected_event_id} ({inv_id}): AC, DC & Expected DC Power", loc="left", pad=20)
            axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), fontsize=7.5, ncol=4, frameon=False)

            # Subplot 2: Irradiance & Module Temperature
            axes[1].axvspan(st_t, et_t + pd.Timedelta(minutes=15), color=ACCENT_RED, alpha=0.13)
            axes[1].plot(win_df["timestamp"], win_df["irradiation_injected"], color=AMBER, linewidth=1.3, label="Irradiance [raw]")
            ax1_t = axes[1].twinx()
            ax1_t.plot(win_df["timestamp"], win_df["module_temp"], color=GREEN_TEAL, linewidth=1.3, label="Module Temp [deg C]")
            ax1_t.grid(False)
            axes[1].set_ylabel("Irradiance\n[raw]")
            ax1_t.set_ylabel("Module Temp [deg C]")
            axes[1].set_title("Irradiance & Module Temperature Context", loc="left")

            # Subplot 3: Detector Flags & Consensus Votes
            axes[2].axvspan(st_t, et_t + pd.Timedelta(minutes=15), color=ACCENT_RED, alpha=0.13)
            det_cols = ["physics_flag", "group_flag", "iforest_flag", "autoencoder_flag", "is_anomaly"]
            det_labels = ["Physics", "Group", "IForest", "Autoencoder", "Consensus (>=2/4)"]
            ts_nums = mdates.date2num(win_df["timestamp"])
            for y_i, (dc, dl) in enumerate(zip(det_cols, det_labels)):
                active = win_df[dc].astype("boolean").fillna(False).astype(bool).values
                axes[2].scatter(
                    win_df["timestamp"][active],
                    np.full(int(active.sum()), y_i),
                    color=ACCENT_RED if dc == "is_anomaly" else NAVY_BLUE,
                    s=28,
                    marker="s",
                )
                axes[2].scatter(
                    win_df["timestamp"][~active],
                    np.full(int((~active).sum()), y_i),
                    color="#E0E4E8",
                    s=12,
                    marker="o",
                )
            axes[2].set_yticks(range(len(det_labels)))
            axes[2].set_yticklabels(det_labels, fontsize=7.8)
            axes[2].invert_yaxis()
            axes[2].set_title("Detector Flags Across Event Window", loc="left")
            axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            fig.subplots_adjust(left=0.13, right=0.89, top=0.94, bottom=0.07)
            st.pyplot(fig, width="stretch")
            plt.close(fig)
            st.caption("*Raw CSV power headers do not specify W vs kW (`dc_power_scaled = raw/10`).")

        with col_fp:
            # 7-Signal Fingerprint Deviations Chart + 7-Cause Score Comparison
            sig_names = [lbl for lbl, _, _ in SIGNALS_CATALOG]
            pct_vals = []
            for _, pfx, _ in SIGNALS_CATALOG:
                v = fp_row.get(f"{pfx}_pct_dev", 0.0)
                val_f = 0.0 if pd.isna(v) else float(v)
                pct_vals.append(float(np.clip(val_f, -120.0, 120.0)))

            fig_r, (ax_f, ax_c) = plt.subplots(2, 1, figsize=(6.2, 6.2), gridspec_kw={"hspace": 0.42})
            colors_f = [ACCENT_RED if v < 0 else NAVY_BLUE for v in pct_vals]
            ax_f.barh(sig_names[::-1], pct_vals[::-1], color=colors_f[::-1], edgecolor="#1A1A1A", linewidth=0.5)
            ax_f.axvline(0.0, color="#111111", linewidth=0.9)
            ax_f.set_xlabel("% Deviation vs Clean Training Baseline (clipped +/-120%)")
            ax_f.set_title("Event Fingerprint Signal Deviations", loc="left")

            plot_df = ev_ranks.iloc[::-1]
            c_bars = [ACCENT_RED if int(rk) == 1 else ("#56B4E9" if int(rk) in (2, 3) else "#B0B0B0") for rk in plot_df["rank"]]
            ax_c.barh(plot_df["cause"], plot_df["final_score"], color=c_bars, edgecolor="#1A1A1A", linewidth=0.5)
            ax_c.scatter(plot_df["signature_score"], plot_df["cause"], color="#111111", marker="d", s=26, zorder=5, label="Signature score")
            ax_c.set_xlim(0.0, 1.15)
            ax_c.set_xlabel("Candidate Cause Score [0 to 1]")
            ax_c.set_title("Root-Cause Ranking (Top-1 vs Alternatives)", loc="left")
            ax_c.legend(loc="lower right", fontsize=7.5)
            fig_r.subplots_adjust(left=0.35, right=0.95, top=0.93, bottom=0.08)
            st.pyplot(fig_r, width="stretch")
            plt.close(fig_r)
    else:
        st.info(f"No injected detector flag rows found around `{st_t}` for `{inv_id}`.")


def render_page2_event_diagnosis(selected_event_id: str) -> None:
    st.subheader(f"Event Diagnosis – Root Cause & Maintenance Action (`{selected_event_id}`)")
    try:
        ev_df = build_event_master_table()
        diagnoses = load_diagnoses_cached(str(RESULTS_DIR / "diagnoses.json"))["diagnoses"]
        fp_df = load_csv_cached(str(RESULTS_DIR / "fingerprints.csv"))
        ranked_df = load_csv_cached(str(RESULTS_DIR / "ranked_causes.csv"))
        cf_df = load_csv_cached(str(RESULTS_DIR / "counterfactual_results.csv"))
        stab_df = load_csv_cached(str(RESULTS_DIR / "stability_experiments.csv"))
    except Exception as exc:
        _show_missing_error(exc)
        return

    ev_row = ev_df[ev_df["event_id"] == selected_event_id].iloc[0]
    diag = next(d for d in diagnoses if d["event_id"] == selected_event_id)
    fp_row = fp_df[fp_df["event_id"] == selected_event_id].iloc[0]
    ev_ranks = ranked_df[ranked_df["event_id"] == selected_event_id].sort_values("rank").copy()
    cf_row = cf_df[cf_df["event_id"] == selected_event_id].iloc[0]
    ev_stab = stab_df[stab_df["event_id"] == selected_event_id]

    tw = diag["time_window"]
    pres_status = str(ev_row["diagnosis_status"])
    sci_status = str(ev_row["confidence_classification"])
    alt_status = str(ev_row["alt_classification"])
    top1_cause = str(diag["top1_cause"])

    # Structured Maintenance Details strictly tied to final status vs top1 cause
    maint_key = "UNKNOWN" if sci_status == "UNKNOWN / NEEDS INVESTIGATION" else top1_cause
    raw_maint = MAINTENANCE_DETAILS.get(maint_key, MAINTENANCE_DETAILS["UNKNOWN"])
    maint_plan = {
        k: v.format(
            inverter_id=diag["inverter_id"],
            time_of_day=tw["time_of_day"],
            start_time=tw["start_time"],
            end_time=tw["end_time"],
        )
        for k, v in raw_maint.items()
    }

    # Immediate Answer Header ("What happened, Why, Evidence, What to do next")
    st.markdown(
        f"""
        <div class="pv-hero">
          <div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:0.5rem;">
            <div><strong>Event:</strong> <code>{diag['event_id']}</code> | <strong>Inverter:</strong> <code>{diag['inverter_id']}</code> |
            <strong>Window:</strong> {tw['start_time']} to {tw['end_time']} ({tw['duration_minutes']:.0f} min, {tw['time_of_day']}, shape=<code>{tw['event_shape']}</code>)</div>
            <div><strong>Presentation Status:</strong> {badge_html(pres_status)} &nbsp; <strong>Scientific Class:</strong> {badge_html(sci_status)}</div>
          </div>
          <div style="margin-top:0.5rem;">
            <strong>What happened &amp; Most Likely Cause:</strong> <code>{top1_cause}</code> (score = <code>{diag['top1_score']:.4f}</code>, vs Top-2 <code>{diag['top2_cause']}</code> = <code>{diag['top2_score']:.4f}</code>).
            {ev_row['diagnosis_status_reason']}
          </div>
          <div style="margin-top:0.4rem;">
            <strong>Recommended Next Action:</strong> <strong>{diag['recommended_action']}</strong>
            <span style="font-size:0.86rem; color:#444444;">(Component localization: inverter <code>{diag['inverter_id']}</code> identified; sub-inverter string/component NOT localized)</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Diagnosis Export Buttons (Section 7: Individual CSV or PDF)
    exp1, exp2, _ = st.columns([1.2, 1.2, 2.6])
    exp1.download_button(
        "Export This Diagnosis (CSV)",
        data=generate_event_csv_bytes(diag, ev_row, ev_ranks, fp_row, cf_row),
        file_name=f"{selected_event_id}_diagnosis.csv",
        mime="text/csv",
        use_container_width=True,
    )
    exp2.download_button(
        "Export This Diagnosis (PDF)",
        data=generate_event_pdf_bytes(diag, ev_row, ev_ranks, fp_row, cf_row, maint_plan),
        file_name=f"{selected_event_id}_diagnosis.pdf",
        mime="application/pdf",
        use_container_width=True,
    )

    # Section 2: All 13 Required Diagnosis Fields Clearly Presented
    st.markdown("### 1. Complete Event Diagnosis Record (All 13 Required Fields)")
    r1, r2, r3, r4 = st.columns(4)
    render_kpi_card(
        r1,
        "1–4. Event & Component",
        f"{diag['event_id']} | {tw['duration_minutes']:.0f} min",
        f"{tw['start_time']} -> {tw['end_time']} | Inverter: {diag['inverter_id']} (sub-part not localized)",
    )
    render_kpi_card(
        r2,
        "5. Most Likely Root Cause",
        f"{top1_cause}",
        f"Final score: {diag['top1_score']:.4f} | #2 {diag['top2_cause']} ({diag['top2_score']:.4f})",
    )
    render_kpi_card(
        r3,
        "7–9. Signature, Granger & CF Type",
        f"Sig: {ev_row['signature_score']:.4f} | G: {fmt_val(ev_row['granger_evidence'])}",
        f"Granger avail={ev_row['granger_available']} | CF: {ev_row['cf_evidence_type']}",
    )
    render_kpi_card(
        r4,
        "10–13. Confidence & Action",
        f"Orig: {fmt_val(ev_row['orig_confidence'])} | Alt: {fmt_val(ev_row['alt_confidence'])}",
        f"Class: {sci_status} (Alt: {alt_status}) | {diag['recommended_action']}",
    )

    # Full 13-Field Audit Table + Alternative Causes
    alt_str = ", ".join(
        f"#{int(r['rank'])} {r['cause']} ({float(r['final_score']):.4f})"
        for _, r in ev_ranks[ev_ranks["rank"] >= 2].iterrows()
    )
    fields_table = pd.DataFrame(
        [
            ("1. Event ID", diag["event_id"]),
            ("2. Start & End Timestamps", f"{tw['start_time']}  to  {tw['end_time']}"),
            ("3. Event Duration", f"{tw['duration_minutes']:.0f} minutes ({tw['time_of_day']}, shape={tw['event_shape']})"),
            ("4. Affected Inverter / Component", f"Inverter `{diag['inverter_id']}` (individual string/module sub-component NOT localized)"),
            ("5. Most Likely Root Cause", f"{top1_cause} (final_score = {diag['top1_score']:.4f})"),
            ("6. Alternative Root Causes (Ranks 2–7)", alt_str),
            ("7. Signature Score", f"{ev_row['signature_score']:.4f}"),
            ("8. Granger Evidence & Availability", f"available={ev_row['granger_available']}, score={fmt_val(ev_row['granger_evidence'])}"),
            ("9. Counterfactual Evidence Type", f"{ev_row['cf_evidence_type']} ({cf_row['counterfactual_validation_status']}, EF={fmt_val(diag['explained_fraction'])})"),
            ("10. Original Confidence Score (Heuristic [0,1], NOT probability)", fmt_val(diag["confidence_score"])),
            ("11. Circular-Aware Alternative Confidence Score (Heuristic [0,1])", fmt_val(ev_row["alt_confidence"])),
            ("12. Confidence Classification", f"Scientific: {sci_status} | Alt: {alt_status} | Presentation: {pres_status}"),
            ("13. Recommended Maintenance Action", diag["recommended_action"]),
        ],
        columns=["Diagnosis Field", "Verified Backend Value"],
    )
    with st.expander("View Exact 13-Field Audit Record & All 7 Candidate Rankings", expanded=False):
        st.dataframe(fields_table, hide_index=True, width="stretch")
        st.dataframe(
            ev_ranks[
                ["rank", "cause", "signature_score", "granger_available", "granger_evidence", "final_score", "n_rules_satisfied", "n_rules_applicable", "supporting_physical_evidence"]
            ],
            hide_index=True,
            width="stretch",
        )

    # Section 3: Explain Why the System Selected This Cause (Observations vs Interpretations)
    st.markdown("### 2. Why the System Selected This Cause (Measured Evidence vs Algorithmic Interpretation)")
    col_obs, col_interp = st.columns([1.15, 1.0])

    with col_obs:
        st.markdown("**A. Measured Observations (Direct Signal Deviations vs Clean Training Baselines)**")
        fp_tbl = build_signal_fingerprint_table(fp_row)
        deviating_sigs = fp_tbl[fp_tbl["Direction"].isin(["positive", "negative"])]
        if not deviating_sigs.empty:
            dev_summary = ", ".join(
                f"{r['Signal']} ({r['% Deviation']:+.2f}%, {r['Direction']})" for _, r in deviating_sigs.iterrows()
            )
            st.markdown(f"- **Measured Deviating Signals:** {dev_summary}")
        else:
            st.markdown("- **Measured Deviating Signals:** None crossed the +/-0.5 z-score unchanged threshold.")
        st.markdown(f"- **Measured Chronological 2-SD Onset Order:** `{fp_row['signal_deviation_order']}`")
        st.markdown(
            f"- **Fingerprint Residual Shape:** `{fp_row['event_shape']}` "
            f"(slope = `{fp_row['residual_slope_pct_per_hr']:.2f} %/hr`, recovery = `{fp_row['residual_in_event_recovery_frac']:.3f}`, "
            f"mean irr-power residual = `{fp_row['irr_power_consistency_mean']:.2f}%`)"
        )
        st.markdown(
            f"- **Conformal Clean-Training Check (Q90 = 14.4063%):** `is_clearly_abnormal = {diag['conformal_abnormality']['is_clearly_abnormal']}`"
        )
        st.dataframe(
            fp_tbl[["Signal", "Clean Baseline Mean", "Event Mean", "% Deviation", "Direction", "Onset Time"]],
            hide_index=True,
            width="stretch",
        )

    with col_interp:
        st.markdown("**B. Algorithmic Interpretations (KG Signature, Granger Precedence, Counterfactual & Alternatives)**")
        top1_row = ev_ranks.iloc[0]
        top2_row = ev_ranks.iloc[1]
        top1_trace = json.loads(str(top1_row["rule_trace_json"]))
        top2_trace = json.loads(str(top2_row["rule_trace_json"]))

        matched_rules = [f"`{k}` ({v['detail']}, sat={v['satisfaction']:.2f})" for k, v in top1_trace.items() if float(v["satisfaction"]) > 0]
        failed_top2 = [f"`{k}` ({v['detail']}, sat={v['satisfaction']:.2f})" for k, v in top2_trace.items() if float(v["satisfaction"]) == 0]

        st.markdown(f"- **Supporting Signature Rules for `{top1_cause}` (`sig={ev_row['signature_score']:.3f}`):**")
        for mr in matched_rules[:5]:
            st.markdown(f"  - {mr}")
        if not matched_rules:
            st.markdown("  - No positive signature rules fired.")

        # Granger predictive precedence note (explicitly separating correlation/precedence from causation)
        g_parts: list[str] = []
        for pred in ("module_temp", "irradiance", "ac_dc_ratio"):
            av = bool(top1_row[f"granger_{pred}_avail"])
            if av:
                g_parts.append(f"`{pred}`: p={float(top1_row[f'granger_{pred}_p']):.4f} (lag={int(top1_row[f'granger_{pred}_lag'])}, n={int(top1_row[f'granger_{pred}_n'])}, reason={top1_row[f'granger_{pred}_reason']})")
            else:
                g_parts.append(f"`{pred}`: **NA** ({top1_row[f'granger_{pred}_reason']})")
        st.markdown(
            f"- **Granger Temporal Precedence (supporting predictive test, NOT proof of causation):** "
            + " | ".join(g_parts)
        )

        # Counterfactual explanation
        st.markdown(
            f"- **Counterfactual Evidence (`{ev_row['cf_evidence_type']}`):** "
            f"`actual={cf_row['actual_power']:.2f}`, `expected={cf_row['expected_power']:.2f}`, "
            f"`counterfactual={fmt_val(cf_row['counterfactual_power'], 2)}`, `EF={fmt_val(diag['explained_fraction'])}` — "
            f"{cf_row['limitations']}"
        )

        # Why alternative causes ranked lower
        st.markdown(
            f"- **Why Alternative Cause #2 (`{top2_row['cause']}`, score=`{float(top2_row['final_score']):.4f}`) Ranked Lower:**"
        )
        if failed_top2:
            for fr in failed_top2[:4]:
                st.markdown(f"  - Unsatisfied rule: {fr}")
        else:
            st.markdown(
                f"  - `{top2_row['cause']}` satisfied comparable rules (`diff={diag['top1_score'] - diag['top2_score']:.4f}`); "
                "physical ambiguity remains and warrants investigation."
            )

    # Section 5: Maintenance Recommendations
    st.markdown("### 3. Maintenance Recommendations & Operator Next Steps")
    m1, m2 = st.columns([1.0, 1.4])
    with m1:
        render_kpi_card(
            m1,
            "Recommended Next Action",
            str(diag["recommended_action"]),
            f"Cause-specific action ({top1_cause}): {diag['top1_cause_specific_recommendation']}",
        )
        st.markdown(
            f"- **Raw Loss Impact ({diag['energy_loss']['unit_status']}):** `{fmt_val(diag['energy_loss']['raw_counterfactual_loss_impact'], 2)}` "
            f"(Priority index = `{fmt_val(diag.get('priority_raw_impact_x_confidence'), 2)}` | Units verified = `{diag.get('priority_units_verified', False)}`)"
        )
    with m2:
        st.markdown(f"- **What to inspect:** {maint_plan['inspect']}")
        st.markdown(f"- **Component / signal to investigate:** {maint_plan['signal_component']}")
        st.markdown(f"- **Suggested verification procedure:** {maint_plan['verification']}")
        st.markdown(f"- **Localization scope:** {maint_plan['localization']}")

    # Confidence & Stability Audit Expander
    with st.expander(f"Confidence Component Breakdown & 20 Stability Perturbation Runs (`{selected_event_id}`)"):
        st.markdown(
            "**Note:** Heuristic confidence scores (`Conf_orig = 0.4*Stab + 0.3*EF + 0.3*Margin`, "
            "`Conf_alt = (0.4/0.7)*Stab + (0.3/0.7)*Margin` on circular cases) are bounded `[0, 1]` decision indices, **never probabilities**."
        )
        st.dataframe(
            ev_stab[
                [
                    "run_id",
                    "window_shift_minutes",
                    "shifted_start_time",
                    "shifted_end_time",
                    "original_top1_cause",
                    "perturbed_top1_cause",
                    "perturbed_top1_score",
                    "perturbed_top2_cause",
                    "perturbed_top2_score",
                    "retained_top1",
                ]
            ],
            hide_index=True,
            width="stretch",
        )

    # Section 6: Supporting Visualizations
    _render_event_evidence_plots(selected_event_id, diag, fp_row, ev_ranks)


# ---------------------------------------------------------------------------
# Supporting Pages 3–6 (Data, Detectors, Evaluation/Calibration, Visuals)
# ---------------------------------------------------------------------------


def render_page3_data_exploration() -> None:
    st.subheader("Data Exploration – Cleaned Plant 1 Telemetry & Quality")
    try:
        agg_df = load_csv_cached(str(DATA_CLEAN_DIR / "plant1_aggregated.csv"), parse_dates=("timestamp",))
        feat_df = load_csv_cached(
            str(DATA_CLEAN_DIR / "features.csv"),
            usecols=("timestamp", "split", "weather_missing", "is_daytime", "is_valid_physics", "dt_minutes", "dc_ramp_rate_per_hr"),
            parse_dates=("timestamp",),
        )
        clean_events = load_csv_cached(str(DATA_CLEAN_DIR / "events.csv"), parse_dates=("start_time", "end_time"))
    except Exception as exc:
        _show_missing_error(exc)
        return

    split_by_ts = feat_df[["timestamp", "split"]].drop_duplicates().set_index("timestamp")["split"].to_dict()
    agg_df = agg_df.copy()
    agg_df["split"] = agg_df["timestamp"].map(split_by_ts).fillna("unknown")

    min_d, max_d = agg_df["timestamp"].min().date(), agg_df["timestamp"].max().date()
    c1, c2, c3 = st.columns([1.4, 1.0, 1.0])
    date_range = c1.date_input("Select Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d, key="data_date")
    d_start, d_end = date_range if isinstance(date_range, tuple) and len(date_range) == 2 else (min_d, max_d)
    split_opt = c2.selectbox("Dataset Split", options=["All (Train + Test)", "train", "test"])
    day_only = c3.checkbox("Daytime only (`is_daytime == True`)", value=False)

    mask = (agg_df["timestamp"].dt.date >= d_start) & (agg_df["timestamp"].dt.date <= d_end)
    f_mask = (feat_df["timestamp"].dt.date >= d_start) & (feat_df["timestamp"].dt.date <= d_end)
    if split_opt != "All (Train + Test)":
        mask &= agg_df["split"] == split_opt
        f_mask &= feat_df["split"] == split_opt
    if day_only:
        mask &= agg_df["is_daytime"].astype(bool)
        f_mask &= feat_df["is_daytime"].astype(bool)
    view_agg, view_feat = agg_df[mask], feat_df[f_mask]

    q1, q2, q3, q4, q5 = st.columns(5)
    render_kpi_card(q1, "Plant Timestamps", f"{len(view_agg):,}", "15-min grid")
    render_kpi_card(q2, "Inverter Rows", f"{len(view_feat):,}", f"Valid physics: {int(view_feat['is_valid_physics'].sum()):,}")
    render_kpi_card(q3, "Weather Missing", f"{int(view_feat['weather_missing'].sum()):,}", "Preserved gaps")
    render_kpi_card(q4, "Missing Ramp Rate", f"{int(view_feat['dc_ramp_rate_per_hr'].isna().sum()):,}", "Gap-guarded")
    render_kpi_card(q5, "Clean Baseline Events", f"{len(clean_events[(clean_events['start_time'].dt.date >= d_start) & (clean_events['start_time'].dt.date <= d_end)])}", "Of 57 clean events")

    if not view_agg.empty:
        fig, axes = plt.subplots(4, 1, figsize=(11.2, 7.6), sharex=True, gridspec_kw={"hspace": 0.24})
        for ax, col_n, col_hex, title, ylab in (
            (axes[0], "ac_power", "#1F4E78", "Plant AC Power", "AC Power*"),
            (axes[1], "dc_power_scaled", ACCENT_RED, "Plant DC Power (Scaled raw/10)", "DC Scaled*"),
            (axes[2], "irradiation", AMBER, "Irradiance", "Irradiance"),
            (axes[3], "module_temp", GREEN_TEAL, "Module Temperature", "Temp [deg C]"),
        ):
            ax.plot(view_agg["timestamp"], view_agg[col_n], color=col_hex, linewidth=0.95)
            ax.set_ylabel(ylab)
            ax.set_title(title, loc="left")
        axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%b %d %H:%M"))
        fig.subplots_adjust(left=0.09, right=0.98, top=0.95, bottom=0.06)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with st.expander("Inspect Raw Input CSVs & Processed Baseline Events"):
        raw_gen, n_gen = load_raw_preview_cached(str(DATA_RAW_DIR / "Plant_1_Generation_Data.csv"), nrows=100)
        raw_wx, n_wx = load_raw_preview_cached(str(DATA_RAW_DIR / "Plant_1_Weather_Sensor_Data.csv"), nrows=100)
        st.markdown(f"**Raw Generation (`{n_gen:,}` rows)** & **Raw Weather (`{n_wx:,}` rows)**")
        st.dataframe(raw_gen.head(50), hide_index=True, width="stretch")
        st.dataframe(raw_wx.head(50), hide_index=True, width="stretch")


def render_page4_anomaly_detection() -> None:
    st.subheader("Anomaly Detection – Individual Detectors & 2-of-4 Consensus")
    try:
        det_metrics = load_csv_cached(str(RESULTS_DIR / "detection_metrics.csv"))
        inj_flags = load_csv_cached(
            str(DATA_INJ_DIR / "injected_detector_flags.csv"),
            usecols=(
                "timestamp",
                "inverter_id",
                "residual_pct_injected",
                "group_benchmark_dc",
                "autoencoder_mse",
                "physics_flag",
                "group_flag",
                "iforest_flag",
                "autoencoder_flag",
                "anomaly_votes",
                "is_anomaly",
                "is_valid_physics_injected",
            ),
            parse_dates=("timestamp",),
        )
    except Exception as exc:
        _show_missing_error(exc)
        return

    det_choice = st.selectbox("Select Detector / Ensemble View", options=list(DETECTOR_SPECS.keys()))
    spec = DETECTOR_SPECS[det_choice]
    flag_col, det_key, score_col = spec["flag_col"], spec["key"], spec["score_col"]

    ov_df = det_metrics[det_metrics["row_type"] == "overall"].copy()
    ov_df["Detector Type"] = np.where(ov_df["detector"] == "consensus", "2-of-4 Consensus", "Individual Detector")
    st.dataframe(
        ov_df[["Detector Type", "detector", "n_obs_evaluated", "obs_precision", "obs_recall", "obs_f1", "n_matched_1to1", "event_detection_rate", "unmatched_events_per_day_proxy"]],
        hide_index=True,
        width="stretch",
    )

    det_events = load_detector_events_cached(
        flag_col,
        str(DATA_INJ_DIR / "injected_detector_flags.csv"),
        str(DATA_INJ_DIR / "injected_events.csv"),
    )
    flagged = inj_flags[inj_flags[flag_col].astype("boolean").fillna(False).astype(bool)].sort_values(["timestamp", "inverter_id"])

    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    for i_ev, ev_r in det_events.iterrows():
        ax.axvspan(pd.Timestamp(ev_r["start_time"]), pd.Timestamp(ev_r["end_time"]) + pd.Timedelta(minutes=15), color=ACCENT_RED if det_key == "consensus" else AMBER, alpha=0.14)
    valid_sub = inj_flags[inj_flags["is_valid_physics_injected"].astype(bool)]
    med_ts = valid_sub.groupby("timestamp")[score_col].median()
    ax.plot(med_ts.index, med_ts.values, color=SLATE, linewidth=0.9, label=f"Median {score_col}")
    if not flagged.empty:
        ax.scatter(flagged["timestamp"], flagged[score_col], color=ACCENT_RED if det_key == "consensus" else NAVY_BLUE, s=16, label=f"Flagged ({len(flagged)})")
    ax.set_ylabel(score_col)
    ax.set_title(f"{det_choice}: Score Trace & Grouped Intervals (n={len(det_events)} events)", loc="left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.legend(loc="upper right", fontsize=8)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    st.dataframe(det_events, hide_index=True, width="stretch")


def render_page5_evaluation_ablation() -> None:
    st.subheader("Evaluation, Ablation & Calibration (Synthetic Injection Benchmark)")
    st.warning(
        "**Synthetic Benchmark Scope:** Detection, attribution, and calibration metrics below use **70 controlled synthetic injections** "
        "(11/70 = 15.7% matched under strict >=50% 1-to-1 overlap). Categories with 0 matched events stay `NA`. "
        "Descriptive calibration over **n = 11 matched events** does not claim statistical calibration or real-world field accuracy."
    )
    try:
        det_m = load_csv_cached(str(RESULTS_DIR / "detection_metrics.csv"))
        attr_m = load_csv_cached(str(RESULTS_DIR / "attribution_metrics.csv"))
        cf_m = load_csv_cached(str(RESULTS_DIR / "counterfactual_metrics.csv"))
        abl_df = load_csv_cached(str(RESULTS_DIR / "ablation_results.csv"))
        cal_df = load_csv_cached(str(RESULTS_DIR / "calibration_results.csv"))
    except Exception as exc:
        _show_missing_error(exc)
        return

    t1, t2, t3, t4 = st.tabs(["Detection Metrics", "Attribution & Counterfactuals", "Ablation Study", "Calibration (n=11)"])
    with t1:
        st.markdown("**Overall Detector Comparison (`n_total_injections = 70`)**")
        st.dataframe(det_m[det_m["row_type"] == "overall"], hide_index=True, width="stretch")
        st.markdown("**2-of-4 Consensus Breakdown by Injected Category (`10` Windows Each)**")
        st.dataframe(det_m[(det_m["row_type"] == "per_category") & (det_m["detector"] == "consensus")], hide_index=True, width="stretch")
    with t2:
        st.markdown("**Attribution Accuracy (`n = 11` Matched Events, 5 Categories `NA`)**")
        st.dataframe(attr_m, hide_index=True, width="stretch")
        st.markdown("**Counterfactual Independence Audit (`32` Events)**")
        st.dataframe(cf_m, hide_index=True, width="stretch")
    with t3:
        st.markdown("**Detection Ablation (`detection`)**")
        st.dataframe(abl_df[(abl_df["ablation_track"] == "detection") & (abl_df["fault_category"] == "ALL")], hide_index=True, width="stretch")
        st.markdown("**Attribution Ablation (`attribution`, incl. 1,000-Trial Random Baseline)**")
        st.dataframe(abl_df[abl_df["ablation_track"] == "attribution"], hide_index=True, width="stretch")
    with t4:
        st.markdown("**Overall ECE & Brier Diagnostics (`n = 11` Matched Cohort)**")
        st.dataframe(cal_df[cal_df["record_type"] == "overall_summary"], hide_index=True, width="stretch")
        st.markdown("**5-Bin Calibration Reliability Table**")
        st.dataframe(cal_df[(cal_df["record_type"] == "calibration_bin") & (cal_df["bin_scheme"] == "5_equal_width_0.2")], hide_index=True, width="stretch")
        st.markdown("**Decision Status & `UNKNOWN` Analysis**")
        st.dataframe(cal_df[cal_df["record_type"] == "decision_class_summary"], hide_index=True, width="stretch")


def render_page6_visualizations() -> None:
    st.subheader("Scientific Visualizations (300-DPI Phase 3 Outputs)")
    try:
        desc_text = load_text_cached(str(RESULTS_DIR / "figure_descriptions.txt"))
    except Exception:
        desc_text = ""

    fig_specs = (
        ("Figure 1 – PV Power & Environment", FIGURES_DIR / "fig1_pv_power_environment.png"),
        ("Figure 2 – Anomaly Detection Comparison", FIGURES_DIR / "fig2_detection_comparison.png"),
        ("Figure 3 – Root-Cause Attribution & Coverage", FIGURES_DIR / "fig3_rootcause_attribution.png"),
        ("Figure 4 – Heuristic Confidence & Counterfactual Analysis", FIGURES_DIR / "fig4_confidence_counterfactual.png"),
    )
    for title, fpath in fig_specs:
        st.markdown(f"**{title}**")
        if fpath.exists():
            st.image(str(fpath), width="stretch")
        else:
            st.error(f"Missing figure file: {fpath}")
        st.divider()
    if desc_text:
        with st.expander("Full Scientific Figure Descriptions"):
            st.code(desc_text, language="text")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    apply_scientific_theme()

    st.markdown(
        """
        <div class="pv-header">
          <p class="pv-title">PV-RCA – Intelligent Solar Power Fault Detection and Root-Cause Attribution</p>
          <p class="pv-subtitle">Event-Level Root-Cause Diagnosis, Evidence Explanation &amp; Maintenance Recommendations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "active_page" not in st.session_state or st.session_state["active_page"] not in PAGES:
        st.session_state["active_page"] = PAGES[0]

    st.sidebar.markdown("## Navigation")
    selected_page = st.sidebar.radio("Dashboard Page", options=list(PAGES), key="active_page")

    event_ids: list[str] = []
    try:
        ev_df = load_csv_cached(str(DATA_INJ_DIR / "injected_events.csv"))
        event_ids = sorted(ev_df["event_id"].astype(str).tolist())
    except Exception:
        event_ids = []

    st.sidebar.markdown("---")
    st.sidebar.markdown("## Event Diagnosis Selector")
    if event_ids:
        if "selected_event_id" not in st.session_state or st.session_state["selected_event_id"] not in event_ids:
            st.session_state["selected_event_id"] = event_ids[0]
        selected_event_id = st.sidebar.selectbox(
            "Select Event ID to Diagnose",
            options=event_ids,
            key="selected_event_id",
        )
    else:
        selected_event_id = ""
        st.sidebar.warning("No consensus events found (`injected_events.csv` missing).")

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Read-only diagnosis dashboard over Phase 1–3 outputs. Confidence indices are heuristic [0, 1] scores, not probabilities."
    )

    if selected_page == PAGES[0]:
        render_page1_main_dashboard()
    elif selected_page == PAGES[1]:
        if selected_event_id:
            render_page2_event_diagnosis(selected_event_id)
        else:
            st.error("Event data unavailable (`injected_events.csv` missing).")
    elif selected_page == PAGES[2]:
        render_page3_data_exploration()
    elif selected_page == PAGES[3]:
        render_page4_anomaly_detection()
    elif selected_page == PAGES[4]:
        render_page5_evaluation_ablation()
    elif selected_page == PAGES[5]:
        render_page6_visualizations()


if __name__ == "__main__":
    main()
