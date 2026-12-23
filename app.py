"""PV-RCA – Interactive Research Dashboard (Phase 3 Step 5).

Read-only Streamlit application presenting the actual pipeline outputs from:
  - data/clean/ (plant1_aggregated.csv, features.csv, events.csv)
  - data/injected/ (injected_detector_flags.csv, injected_events.csv, test_set_labels.csv)
  - results/ (fingerprints.csv, ranked_causes.csv, diagnoses.json, counterfactual_results.csv,
              stability_experiments.csv, detection_metrics.csv, attribution_metrics.csv,
              counterfactual_metrics.csv, ablation_results.csv, calibration_results.csv,
              figures/*.png, figure_descriptions.txt)

Never modifies data, thresholds, rankings, confidence scores, or upstream outputs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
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
    "Page 1 – Executive Overview",
    "Page 2 – Data Exploration",
    "Page 3 – Anomaly Detection",
    "Page 4 – Root-Cause Diagnosis",
    "Page 5 – Confidence & Counterfactual Analysis",
    "Page 6 – Evaluation & Ablation",
    "Page 7 – Scientific Visualizations",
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
        "kind": "Individual Detector (Residual % vs train 3*IQR/bounds)",
    },
    "Group Peer Benchmark Detector (group_flag)": {
        "flag_col": "group_flag",
        "key": "group",
        "score_col": "group_benchmark_dc",
        "kind": "Individual Detector (Irradiance/Temp rolling peer group)",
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
    ("DC Power", "dc_power", "raw plant-inverter units"),
    ("AC Power", "ac_power", "raw plant-inverter units"),
    ("Performance Ratio", "performance_ratio", "dimensionless"),
    ("Irradiance", "irradiance", "raw sensor units"),
    ("Module Temp", "module_temp", "deg C"),
    ("AC / DC Ratio", "ac_dc_ratio", "dimensionless"),
    ("Irr-Power Consistency", "irr_power_consistency", "residual %"),
)


# ---------------------------------------------------------------------------
# Read-only cached data loaders (separated from UI rendering)
# ---------------------------------------------------------------------------


def _require_file(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Required pipeline output missing: {path}")
    return path


@st.cache_data(show_spinner=False)
def load_csv_cached(path_str: str, usecols: tuple[str, ...] | None = None, parse_dates: tuple[str, ...] = ()) -> pd.DataFrame:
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
def load_detector_events_cached(flag_col: str, inj_flags_path: str, inj_events_path: str) -> pd.DataFrame:
    """Reconstruct read-only events for any detector using 03_detect.group_anomaly_events."""
    if flag_col == "is_anomaly":
        return load_csv_cached(inj_events_path, parse_dates=("start_time", "end_time"))
    import importlib.util
    import sys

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
# Styling & formatting helpers
# ---------------------------------------------------------------------------


def apply_scientific_theme() -> None:
    st.set_page_config(
        page_title="PV-RCA – Solar PV Fault Detection & Root-Cause Attribution",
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
            "font.size": 9.2,
            "axes.titlesize": 10.5,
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
            padding: 0.4rem 0 0.4rem 1rem;
            margin-bottom: 1.0rem;
        }}
        .pv-title {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {DARK_TEXT};
            margin: 0;
            line-height: 1.25;
        }}
        .pv-subtitle {{
            font-size: 0.96rem;
            color: {MUTED_TEXT};
            margin: 0.25rem 0 0 0;
        }}
        .pv-card {{
            background: #FFFFFF;
            border: 1px solid #DCE0E5;
            border-top: 3px solid {ACCENT_RED};
            border-radius: 6px;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.5rem;
        }}
        .pv-kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            color: {MUTED_TEXT};
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }}
        .pv-kpi-val {{
            font-size: 1.38rem;
            font-weight: 700;
            color: {DARK_TEXT};
            margin-top: 0.15rem;
        }}
        .pv-kpi-sub {{
            font-size: 0.78rem;
            color: #555555;
            margin-top: 0.15rem;
        }}
        .pv-warn-box {{
            background: #FFF5F5;
            border: 1px solid #E5A0A0;
            border-left: 5px solid {ACCENT_RED};
            border-radius: 4px;
            padding: 0.75rem 1rem;
            color: #3A1010;
            font-size: 0.9rem;
            margin: 0.6rem 0 1.0rem 0;
        }}
        .pv-badge {{
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 4px;
            font-weight: 700;
            font-size: 0.82rem;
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


def status_badge_html(status: str) -> str:
    if status == "HIGH":
        cls = "badge-high"
    elif status == "MEDIUM":
        cls = "badge-med"
    else:
        cls = "badge-unk"
    return f'<span class="pv-badge {cls}">{status}</span>'


def fmt_val(val: Any, digits: int = 4) -> str:
    if val is None or pd.isna(val):
        return "NA"
    if isinstance(val, (int, np.integer)):
        return f"{int(val)}"
    return f"{float(val):.{digits}f}"


def _show_missing_error(exc: Exception) -> None:
    st.error(
        f"Data loading error: {exc}\n\nRun `python run_all.py` from `pv_rca/` to generate all required outputs."
    )


# ---------------------------------------------------------------------------
# Reusable event-inspection component (Page 4 & Page 5 share selected event)
# ---------------------------------------------------------------------------


def build_signal_fingerprint_table(fp_row: pd.Series) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for label, prefix, unit in SIGNALS_CATALOG:
        rows.append(
            {
                "Signal": label,
                "Unit": unit,
                "Clean Train Baseline Mean": fp_row.get(f"{prefix}_baseline_mean", np.nan),
                "Event Mean": fp_row.get(f"{prefix}_mean", np.nan),
                "Event Min": fp_row.get(f"{prefix}_min", np.nan),
                "Event Max": fp_row.get(f"{prefix}_max", np.nan),
                "% Deviation": fp_row.get(f"{prefix}_pct_dev", np.nan),
                "Direction": str(fp_row.get(f"{prefix}_direction", "NA")),
                "Onset Time": str(fp_row.get(f"{prefix}_onset_time", "NA"))
                if pd.notna(fp_row.get(f"{prefix}_onset_time", np.nan))
                else "NA",
            }
        )
    return pd.DataFrame(rows)


def render_event_full_summary_header(diag: dict[str, Any], cal_row: pd.Series) -> None:
    tw = diag["time_window"]
    orig_st = str(diag["final_status"])
    alt_st = str(cal_row["alt_status"])
    c1, c2, c3, c4 = st.columns([1.2, 1.3, 1.2, 1.5])
    c1.markdown(f"**Event ID:** `{diag['event_id']}`  \n**Inverter:** `{diag['inverter_id']}`")
    c2.markdown(f"**Window:** `{tw['start_time']}` to `{tw['end_time']}`  \n**Duration:** `{tw['duration_minutes']:.0f} min` (`{tw['time_of_day']}`, `{tw['event_shape']}`)")
    c3.markdown(
        f"**Top-1 Cause:** `{diag['top1_cause']}`  \n"
        f"**Action:** {diag['recommended_action']}"
    )
    c4.markdown(
        f"**Original Status:** {status_badge_html(orig_st)}  \n"
        f"**Alt (Circular-Aware):** {status_badge_html(alt_st)}",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page Renderers (Pages 1 to 7)
# ---------------------------------------------------------------------------


def render_page1_overview() -> None:
    st.subheader("Page 1 – Executive Overview")
    try:
        agg_df = load_csv_cached(str(DATA_CLEAN_DIR / "plant1_aggregated.csv"), parse_dates=("timestamp",))
        clean_feat = load_csv_cached(
            str(DATA_CLEAN_DIR / "features.csv"),
            usecols=("timestamp", "split", "is_valid_physics"),
            parse_dates=("timestamp",),
        )
        inj_flags = load_csv_cached(
            str(DATA_INJ_DIR / "injected_detector_flags.csv"),
            usecols=("timestamp", "inverter_id", "is_valid_physics_injected", "is_anomaly"),
            parse_dates=("timestamp",),
        )
        labels_df = load_csv_cached(str(DATA_INJ_DIR / "test_set_labels.csv"))
        det_metrics = load_csv_cached(str(RESULTS_DIR / "detection_metrics.csv"))
        attr_metrics = load_csv_cached(str(RESULTS_DIR / "attribution_metrics.csv"))
        cal_df = load_csv_cached(str(RESULTS_DIR / "calibration_results.csv"))
        diag_payload = load_diagnoses_cached(str(RESULTS_DIR / "diagnoses.json"))
    except Exception as exc:
        _show_missing_error(exc)
        return

    diagnoses = diag_payload["diagnoses"]
    cons_row = det_metrics[(det_metrics["row_type"] == "overall") & (det_metrics["detector"] == "consensus")].iloc[0]
    attr_row = attr_metrics[attr_metrics["row_type"] == "overall"].iloc[0]
    ev_audit = cal_df[cal_df["record_type"] == "event_audit"]

    orig_counts = ev_audit["orig_status"].value_counts().to_dict()
    alt_counts = ev_audit["alt_status"].value_counts().to_dict()

    n_valid_test = int(cons_row["n_obs_valid_physics"])
    n_tot_clean = len(clean_feat)
    n_det_ev = int(cons_row["n_detected_events_total"])
    n_inj = int(cons_row["n_total_injections"])
    n_matched = int(cons_row["n_matched_1to1"])
    cov_pct = float(cons_row["event_detection_rate"]) * 100.0
    top1_acc = float(attr_row["top1_accuracy"]) * 100.0
    top2_acc = float(attr_row["top2_accuracy"]) * 100.0

    # Balanced KPI Rows (explicit Top-1, Top-2, Coverage, Observations, Events, Injections, Confidence)
    k1, k2, k3, k4 = st.columns(4)
    render_kpi_card(
        k1,
        "Total Observations",
        f"{n_tot_clean:,}",
        f"Test valid-physics: {n_valid_test:,} / {len(inj_flags):,}",
    )
    render_kpi_card(
        k2,
        "Detected Events",
        f"{n_det_ev}",
        f"Consensus test ({int(cons_row['n_baseline_only_events'])} base, 1 hybrid, {int(cons_row['n_newly_detected_inj_overlap'])} new)",
    )
    render_kpi_card(
        k3,
        "Injected Fault Windows",
        f"{n_inj}",
        f"{labels_df['fault_type'].nunique()} fault types (10 each)",
    )
    render_kpi_card(
        k4,
        "Consensus Coverage",
        f"{cov_pct:.1f}% ({n_matched}/{n_inj})",
        "Strict 1-to-1 >=50% overlap limit",
    )

    k5, k6, k7 = st.columns(3)
    render_kpi_card(
        k5,
        "Top-1 Attribution Accuracy",
        f"{top1_acc:.1f}% ({int(attr_row['top1_correct'])}/{n_matched})",
        "Evaluated on 11 matched events (5 categories NA)",
    )
    render_kpi_card(
        k6,
        "Top-2 Attribution Accuracy",
        f"{top2_acc:.1f}% ({int(attr_row['top2_correct'])}/{n_matched})",
        f"Non-UNKNOWN Top-1: {float(attr_row['decision_non_unknown_top1_accuracy'])*100:.1f}% (n={int(attr_row['n_evaluated_non_unknown'])})",
    )
    render_kpi_card(
        k7,
        "Confidence Distribution (32)",
        f"HIGH: {orig_counts.get('HIGH', 0)} | MED: {orig_counts.get('MEDIUM', 0)} | UNK: {orig_counts.get('UNKNOWN / NEEDS INVESTIGATION', 0)}",
        f"Circular-Aware Alt: HIGH: {alt_counts.get('HIGH', 0)} | MED: {alt_counts.get('MEDIUM', 0)} | UNK: {alt_counts.get('UNKNOWN / NEEDS INVESTIGATION', 0)}",
    )

    st.markdown(
        f"""
        <div class="pv-warn-box">
          <strong>Important Coverage & Generalization Limitation:</strong> Under frozen Phase 1 thresholds, the
          2-of-4 consensus detector achieved <strong>{cov_pct:.1f}% event-level detection coverage ({n_matched}/{n_inj} injected windows)</strong>
          with >=50% overlap (matching <code>partial_shading</code> 5/10 and <code>grid_curtailment</code> 6/10, while 5 of 7 categories had
          0/10 matched events). Consequently, attribution &amp; calibration cover only those <strong>{n_matched} synthetic fault events</strong>,
          not real-world field failure prevalence.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.45, 1.0])
    with col_left:
        st.markdown("**Plant AC Power & Environmental Overview (Clean Plant 1, May 15 – Jun 17, 2020)**")
        test_start = pd.Timestamp(clean_feat[clean_feat["split"] == "test"]["timestamp"].min())
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 4.6), sharex=True, gridspec_kw={"hspace": 0.16})
        ax1.plot(agg_df["timestamp"], agg_df["ac_power"], color="#1F4E78", linewidth=0.95)
        ax1.axvline(test_start, color=ACCENT_RED, linestyle="--", linewidth=1.2, label="Test Split Start (2020-06-04)")
        ax1.set_ylabel("AC Power\n[raw plant units*]")
        ax1.set_title("Plant-Aggregated AC Power", loc="left")
        ax1.legend(loc="upper right", fontsize=8.0)

        ax2.plot(agg_df["timestamp"], agg_df["irradiation"], color=AMBER, linewidth=0.9, label="Irradiance [raw sensor]")
        ax2_t = ax2.twinx()
        ax2_t.plot(agg_df["timestamp"], agg_df["module_temp"], color=GREEN_TEAL, linewidth=0.85, alpha=0.85, label="Module Temp [deg C]")
        ax2_t.grid(False)
        ax2.axvline(test_start, color=ACCENT_RED, linestyle="--", linewidth=1.2)
        ax2.set_ylabel("Irradiance\n[raw sensor units]")
        ax2_t.set_ylabel("Module Temp [deg C]")
        ax2.set_title("Environmental Conditions (Irradiance & Module Temperature)", loc="left")
        ax2.xaxis.set_major_locator(mdates.DayLocator(interval=4))
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        fig.subplots_adjust(left=0.11, right=0.90, top=0.93, bottom=0.10)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        st.caption("*Raw CSV power column headers do not verify W vs kW.")

    with col_right:
        st.markdown("**Detection Performance Summary (Step 1 Output)**")
        det_ov = det_metrics[det_metrics["row_type"] == "overall"][
            [
                "detector",
                "obs_precision",
                "obs_recall",
                "obs_f1",
                "n_matched_1to1",
                "event_detection_rate",
                "unmatched_events_per_day_proxy",
            ]
        ].copy()
        det_ov["event_detection_rate"] = (det_ov["event_detection_rate"] * 100.0).map(lambda v: f"{v:.1f}%")
        det_ov.columns = ["Detector", "Obs Prec.", "Obs Recall", "Obs F1", "Matched (/70)", "Event Cov.", "Unm./Day (Proxy)"]
        st.dataframe(det_ov, hide_index=True, width="stretch")

        latest_diag = diagnoses[-1]
        latest_cal = ev_audit[ev_audit["event_id"] == latest_diag["event_id"]].iloc[0]
        st.markdown(f"**Latest Available Diagnosis (`{latest_diag['event_id']}`)**")
        st.markdown(
            f"""
            <div class="pv-card">
              <div><strong>Inverter:</strong> <code>{latest_diag['inverter_id']}</code> |
              <strong>Window:</strong> {latest_diag['time_window']['start_time']} to {latest_diag['time_window']['end_time']}</div>
              <div style="margin-top:0.35rem;"><strong>Top-1 Candidate:</strong> <code>{latest_diag['top1_cause']}</code>
              (score={latest_diag['top1_score']:.4f}, margin={latest_diag['normalized_ranking_margin']:.4f})</div>
              <div style="margin-top:0.35rem;"><strong>Confidence:</strong> {fmt_val(latest_diag['confidence_score'])}
              | {status_badge_html(latest_diag['final_status'])}
              | <strong>Alt Status:</strong> {status_badge_html(str(latest_cal['alt_status']))}</div>
              <div style="margin-top:0.35rem;"><strong>Recommended Action:</strong> {latest_diag['recommended_action']}</div>
              <div style="margin-top:0.25rem; font-size:0.8rem; color:#555555;">
                Counterfactual status: <code>{latest_diag['counterfactual_validation_status']}</code> | Units verified: <code>{latest_diag['energy_loss']['units_verified']}</code>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_page2_data_exploration() -> None:
    st.subheader("Page 2 – Data Exploration (Cleaned Plant 1 Datasets)")
    try:
        agg_df = load_csv_cached(str(DATA_CLEAN_DIR / "plant1_aggregated.csv"), parse_dates=("timestamp",))
        feat_df = load_csv_cached(
            str(DATA_CLEAN_DIR / "features.csv"),
            usecols=(
                "timestamp",
                "split",
                "weather_missing",
                "is_daytime",
                "is_valid_physics",
                "dt_minutes",
                "dc_ramp_rate_per_hr",
                "performance_ratio",
            ),
            parse_dates=("timestamp",),
        )
        clean_events = load_csv_cached(str(DATA_CLEAN_DIR / "events.csv"), parse_dates=("start_time", "end_time"))
    except Exception as exc:
        _show_missing_error(exc)
        return

    split_by_ts = feat_df[["timestamp", "split"]].drop_duplicates().set_index("timestamp")["split"].to_dict()
    agg_df = agg_df.copy()
    agg_df["split"] = agg_df["timestamp"].map(split_by_ts).fillna("unknown")

    min_d = agg_df["timestamp"].min().date()
    max_d = agg_df["timestamp"].max().date()

    c1, c2, c3 = st.columns([1.4, 1.0, 1.0])
    date_range = c1.date_input("Select Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        d_start, d_end = date_range
    else:
        d_start, d_end = min_d, max_d
    split_opt = c2.selectbox("Dataset Split Filter", options=["All (Train + Test)", "train", "test"])
    day_only = c3.checkbox("Daytime timestamps only (`is_daytime == True`)", value=False)

    mask = (agg_df["timestamp"].dt.date >= d_start) & (agg_df["timestamp"].dt.date <= d_end)
    if split_opt != "All (Train + Test)":
        mask &= agg_df["split"] == split_opt
    if day_only:
        mask &= agg_df["is_daytime"].astype(bool)
    view_agg = agg_df[mask].copy()

    f_mask = (feat_df["timestamp"].dt.date >= d_start) & (feat_df["timestamp"].dt.date <= d_end)
    if split_opt != "All (Train + Test)":
        f_mask &= feat_df["split"] == split_opt
    if day_only:
        f_mask &= feat_df["is_daytime"].astype(bool)
    view_feat = feat_df[f_mask]

    # Data quality summary cards
    q1, q2, q3, q4, q5 = st.columns(5)
    render_kpi_card(q1, "Plant Timestamps", f"{len(view_agg):,}", "15-min aggregated grid")
    render_kpi_card(q2, "Inverter Rows", f"{len(view_feat):,}", f"Valid physics: {int(view_feat['is_valid_physics'].sum()):,}")
    render_kpi_card(q3, "Weather Missing", f"{int(view_feat['weather_missing'].sum()):,}", "Rows flagged weather_missing")
    render_kpi_card(
        q4,
        "Missing Ramp Rate",
        f"{int(view_feat['dc_ramp_rate_per_hr'].isna().sum()):,}",
        "Guarded across time gaps != 15m",
    )
    render_kpi_card(
        q5,
        "Baseline Events",
        f"{len(clean_events[(clean_events['start_time'].dt.date >= d_start) & (clean_events['start_time'].dt.date <= d_end)])}",
        "Out of 57 clean events",
    )

    if view_agg.empty:
        st.warning("No observations match the selected date range and filters.")
        return

    fig, axes = plt.subplots(4, 1, figsize=(11.5, 8.2), sharex=True, gridspec_kw={"hspace": 0.24})
    axes[0].plot(view_agg["timestamp"], view_agg["ac_power"], color="#1F4E78", linewidth=1.0)
    axes[0].set_ylabel("AC Power\n[raw plant units*]")
    axes[0].set_title("Plant AC Power Over Selected Range", loc="left")

    axes[1].plot(view_agg["timestamp"], view_agg["dc_power_scaled"], color=ACCENT_RED, linewidth=1.0)
    axes[1].set_ylabel("DC Power (scaled)\n[raw/10 units*]")
    axes[1].set_title("Plant DC Power (Scaled, raw / 10) Over Selected Range", loc="left")

    axes[2].plot(view_agg["timestamp"], view_agg["irradiation"], color=AMBER, linewidth=1.0)
    axes[2].set_ylabel("Irradiance\n[raw sensor units]")
    axes[2].set_title("Irradiance Over Selected Range", loc="left")

    axes[3].plot(view_agg["timestamp"], view_agg["module_temp"], color=GREEN_TEAL, linewidth=1.0)
    axes[3].set_ylabel("Module Temp\n[deg C]")
    axes[3].set_title("Module Temperature Over Selected Range", loc="left")
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%b %d %H:%M"))
    fig.subplots_adjust(left=0.10, right=0.98, top=0.95, bottom=0.06)
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.caption("*Raw CSV power headers do not specify W vs kW; `dc_power_scaled = dc_power_raw / 10.0` aligns DC and AC magnitudes.")

    with st.expander("Inspect Raw Source Data & Processed Clean Datasets"):
        t_proc, t_raw = st.tabs(["Processed Aggregated & Baseline Events", "Raw Input CSVs (Read-Only Previews)"])
        with t_proc:
            st.markdown(f"**Filtered Aggregated Plant Series (`data/clean/plant1_aggregated.csv`, {len(view_agg):,} rows)**")
            st.dataframe(
                view_agg[
                    ["timestamp", "split", "n_inverters", "dc_power_raw", "dc_power_scaled", "ac_power", "irradiation", "module_temp", "ambient_temp", "weather_missing", "is_daytime"]
                ],
                hide_index=True,
                width="stretch",
            )
            st.markdown("**Clean Baseline Events (`data/clean/events.csv`, 57 events)**")
            st.dataframe(clean_events, hide_index=True, width="stretch")
        with t_raw:
            raw_gen_df, raw_gen_n = load_raw_preview_cached(str(DATA_RAW_DIR / "Plant_1_Generation_Data.csv"), nrows=200)
            raw_wx_df, raw_wx_n = load_raw_preview_cached(str(DATA_RAW_DIR / "Plant_1_Weather_Sensor_Data.csv"), nrows=200)
            st.markdown(f"**Raw Generation (`Plant_1_Generation_Data.csv`, total rows={raw_gen_n:,}, showing first 200)**")
            st.dataframe(raw_gen_df, hide_index=True, width="stretch")
            st.markdown(f"**Raw Weather (`Plant_1_Weather_Sensor_Data.csv`, total rows={raw_wx_n:,}, showing first 200)**")
            st.dataframe(raw_wx_df, hide_index=True, width="stretch")


def render_page3_anomaly_detection() -> None:
    st.subheader("Page 3 – Anomaly Detection Comparison & Flag Explorer")
    st.info(
        "Individual detectors (`physics_flag`, `group_flag`, `iforest_flag`, `autoencoder_flag`) operate independently; "
        "the **Full 2-of-4 Consensus (`is_anomaly`)** triggers only when at least 2 of the 4 detectors agree at the same inverter-timestamp."
    )
    try:
        det_metrics = load_csv_cached(str(RESULTS_DIR / "detection_metrics.csv"))
        inj_events = load_csv_cached(str(DATA_INJ_DIR / "injected_events.csv"), parse_dates=("start_time", "end_time"))
        clean_events = load_csv_cached(str(DATA_CLEAN_DIR / "events.csv"), parse_dates=("start_time", "end_time"))
        inj_flags = load_csv_cached(
            str(DATA_INJ_DIR / "injected_detector_flags.csv"),
            usecols=(
                "timestamp",
                "inverter_id",
                "dc_power_injected",
                "ac_power_injected",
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
    flag_col = spec["flag_col"]
    det_key = spec["key"]

    st.markdown(f"**Detector Classification:** {spec['kind']}")

    # Comparison table separating Individual Detectors from Consensus
    ov_df = det_metrics[det_metrics["row_type"] == "overall"].copy()
    ov_df["Detector Type"] = np.where(ov_df["detector"] == "consensus", "2-of-4 Consensus Ensemble", "Individual Detector")
    comp_cols = [
        "Detector Type",
        "detector",
        "n_obs_evaluated",
        "obs_precision",
        "obs_recall",
        "obs_f1",
        "n_matched_1to1",
        "event_detection_rate",
        "n_detected_events_total",
        "n_unmatched_new_events",
        "unmatched_events_per_day_proxy",
    ]
    st.markdown("**All-Detector Comparison (Phase 3 Step 1 `detection_metrics.csv`)**")
    st.dataframe(ov_df[comp_cols], hide_index=True, width="stretch")

    # Reconstruct selected detector events via frozen 03_detect rules (purely read-only)
    det_events = load_detector_events_cached(
        flag_col,
        str(DATA_INJ_DIR / "injected_detector_flags.csv"),
        str(DATA_INJ_DIR / "injected_events.csv"),
    )

    # Selected detector metrics & flagged timestamps
    sel_metric = ov_df[ov_df["detector"] == det_key].iloc[0]
    flagged = inj_flags[inj_flags[flag_col].astype("boolean").fillna(False).astype(bool)].sort_values(["timestamp", "inverter_id"])

    m1, m2, m3, m4, m5 = st.columns(5)
    render_kpi_card(m1, "Flagged Observations", f"{len(flagged):,}", f"Out of {int(sel_metric['n_obs_evaluated']):,} evaluated")
    render_kpi_card(m2, "Obs Precision / Recall", f"{sel_metric['obs_precision']:.3f} / {sel_metric['obs_recall']:.3f}", f"F1: {sel_metric['obs_f1']:.3f}")
    render_kpi_card(m3, "Detected Events", f"{len(det_events)}", f"Metrics table: {int(sel_metric['n_detected_events_total'])} events (>=30m)")
    render_kpi_card(m4, "Matched Injections", f"{int(sel_metric['n_matched_1to1'])} / 70", f"Coverage: {sel_metric['event_detection_rate']*100:.1f}%")
    render_kpi_card(m5, "Unmatched Proxy Rate", f"{sel_metric['unmatched_events_per_day_proxy']:.3f}/day", f"{int(sel_metric['n_unmatched_new_events'])} unmatched / 14d")

    # Visualize anomaly scores & shaded anomaly event intervals
    c_left, c_right = st.columns([1.2, 1.0])
    with c_left:
        st.markdown(f"**Flagged Timestamps, Score Trace & Shaded Event Intervals (`{flag_col}`)**")
        valid_sub = inj_flags[inj_flags["is_valid_physics_injected"].astype(bool)].copy()
        score_col = spec["score_col"]
        fig, ax = plt.subplots(figsize=(8.8, 3.8))
        for idx_ev, ev_r in det_events.iterrows():
            st_t = pd.Timestamp(ev_r["start_time"])
            et_t = pd.Timestamp(ev_r["end_time"]) + pd.Timedelta(minutes=15)
            ax.axvspan(
                st_t,
                et_t,
                color=ACCENT_RED if det_key == "consensus" else "#F0A860",
                alpha=0.14,
                zorder=1,
                label="Grouped Event Interval" if idx_ev == det_events.index[0] else None,
            )
        daily_ts = valid_sub.groupby("timestamp")[score_col].median()
        ax.plot(daily_ts.index, daily_ts.values, color="#6C757D", linewidth=0.85, zorder=2, label=f"Median {score_col} (valid test)")
        if not flagged.empty:
            ax.scatter(
                flagged["timestamp"],
                flagged[score_col],
                color=ACCENT_RED if det_key == "consensus" else NAVY_BLUE,
                s=18,
                alpha=0.85,
                zorder=4,
                label=f"Flagged ({flag_col}, n={len(flagged)})",
            )
        ax.set_ylabel(score_col)
        ax.set_title(f"{det_choice} — Score Trace & Shaded Anomaly Intervals", loc="left")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.legend(loc="upper right", fontsize=7.6)
        fig.subplots_adjust(left=0.11, right=0.95, top=0.91, bottom=0.12)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with c_right:
        st.markdown(f"**{det_key.title()} Event Durations vs Clean Baseline Test Events**")
        fig2, ax2 = plt.subplots(figsize=(6.8, 3.8))
        clean_test_ev = clean_events[clean_events["split"] == "test"]
        max_dur = max(float(det_events["duration_minutes"].max()) if not det_events.empty else 225.0, float(clean_test_ev["duration_minutes"].max()), 210.0)
        bins = list(range(15, int(max_dur) + 45, 30))
        ax2.hist(
            [clean_test_ev["duration_minutes"], det_events["duration_minutes"]],
            bins=bins,
            color=["#4C72B0", ACCENT_RED if det_key == "consensus" else NAVY_BLUE],
            edgecolor="#1A1A1A",
            label=[f"Clean Baseline Test (n={len(clean_test_ev)})", f"{det_key} Test Events (n={len(det_events)})"],
        )
        ax2.set_xlabel("Event Duration [minutes]")
        ax2.set_ylabel("Event Count")
        ax2.set_title("Event Duration Distribution", loc="left")
        ax2.legend(loc="upper right", fontsize=7.8)
        fig2.tight_layout()
        st.pyplot(fig2, width="stretch")
        plt.close(fig2)

    st.markdown(f"**Grouped Event Intervals for `{det_choice}` (n={len(det_events)})**")
    st.dataframe(det_events, hide_index=True, width="stretch")

    st.markdown(f"**Flagged Observations Sample / Explorer (`{flag_col}`)**")
    inv_filter = st.multiselect("Filter by Inverter ID (optional)", options=sorted(flagged["inverter_id"].unique().tolist()))
    f_view = flagged[flagged["inverter_id"].isin(inv_filter)] if inv_filter else flagged
    st.dataframe(f_view.head(500), hide_index=True, width="stretch")
    if len(f_view) > 500:
        st.caption(f"Showing first 500 of {len(f_view):,} flagged observations.")


def render_page4_rootcause(selected_event_id: str) -> None:
    st.subheader("Page 4 – Root-Cause Diagnosis & Event Fingerprinting")
    try:
        fp_df = load_csv_cached(str(RESULTS_DIR / "fingerprints.csv"))
        ranked_df = load_csv_cached(str(RESULTS_DIR / "ranked_causes.csv"))
        cal_df = load_csv_cached(str(RESULTS_DIR / "calibration_results.csv"))
        diagnoses = load_diagnoses_cached(str(RESULTS_DIR / "diagnoses.json"))["diagnoses"]
    except Exception as exc:
        _show_missing_error(exc)
        return

    diag = next(d for d in diagnoses if d["event_id"] == selected_event_id)
    fp_row = fp_df[fp_df["event_id"] == selected_event_id].iloc[0]
    ev_ranks = ranked_df[ranked_df["event_id"] == selected_event_id].sort_values("rank").copy()
    cal_row = cal_df[(cal_df["record_type"] == "event_audit") & (cal_df["event_id"] == selected_event_id)].iloc[0]

    render_event_full_summary_header(diag, cal_row)

    # Top-1 / Top-2 / Top-3 + Maintenance Action cards
    r1, r2, r3, r4 = st.columns(4)
    render_kpi_card(r1, "Top-1 Candidate Cause", str(diag["top1_cause"]), f"Final score: {diag['top1_score']:.4f}")
    render_kpi_card(r2, "Top-2 Candidate Cause", str(diag["top2_cause"]), f"Final score: {diag['top2_score']:.4f}")
    render_kpi_card(r3, "Top-3 Candidate Cause", str(diag["top3_cause"]), f"Final score: {diag['top3_score']:.4f}")
    render_kpi_card(
        r4,
        "Recommended Action",
        str(diag["recommended_action"]),
        f"Cause-specific: {diag['top1_cause_specific_recommendation']} | Units verified: {diag['energy_loss']['units_verified']}",
    )

    col_chart, col_info = st.columns([1.3, 1.0])
    with col_chart:
        st.markdown("**Seven Candidate Cause Rankings (`ranked_causes.csv`)**")
        plot_df = ev_ranks.iloc[::-1]
        fig, ax = plt.subplots(figsize=(7.6, 4.0))
        colors = [ACCENT_RED if int(rk) == 1 else ("#56B4E9" if int(rk) in (2, 3) else "#B0B0B0") for rk in plot_df["rank"]]
        bars = ax.barh(plot_df["cause"], plot_df["final_score"], color=colors, edgecolor="#1A1A1A", linewidth=0.6)
        ax.scatter(plot_df["signature_score"], plot_df["cause"], color="#111111", marker="d", s=36, zorder=5, label="Signature score")
        for bar, g_av, g_sc in zip(bars, plot_df["granger_available"], plot_df["granger_evidence"]):
            g_str = f" | G={float(g_sc):.2f}" if bool(g_av) and pd.notna(g_sc) else " | G=NA"
            ax.text(bar.get_width() + 0.015, bar.get_y() + bar.get_height() / 2.0, f"{bar.get_width():.3f}{g_str}", va="center", fontsize=8.0)
        ax.set_xlim(0.0, 1.24)
        ax.set_xlabel("Score [0 to 1]")
        ax.set_title(f"{selected_event_id}: Final Score vs Signature Score & Granger Availability", loc="left")
        ax.legend(loc="lower right", fontsize=8.0)
        fig.subplots_adjust(left=0.11, right=0.90, top=0.93, bottom=0.10)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with col_info:
        st.markdown("**Event Metadata & Chronological Onset Order (`fingerprints.csv`)**")
        st.markdown(
            f"""
            <div class="pv-card">
              <div><strong>Onset Order:</strong> <code>{fp_row['signal_deviation_order']}</code></div>
              <div style="margin-top:0.35rem;"><strong>Event Shape / Slope:</strong> <code>{fp_row['event_shape']}</code>
              (slope = <code>{fp_row['residual_slope_pct_per_hr']:.2f} %/hr</code>, recovery = <code>{fp_row['residual_in_event_recovery_frac']:.3f}</code>)</div>
              <div style="margin-top:0.35rem;"><strong>Mean Residual:</strong> <code>{fp_row['irr_power_consistency_mean']:.2f}%</code>
              [min={fp_row['irr_power_consistency_min']:.2f}%, max={fp_row['irr_power_consistency_max']:.2f}%]</div>
              <div style="margin-top:0.35rem;"><strong>Completeness:</strong> complete=<code>{bool(fp_row['is_complete_fingerprint'])}</code>, missing=<code>{fp_row['missing_signals']}</code></div>
              <div style="margin-top:0.35rem;"><strong>Raw Impact ({diag['energy_loss']['unit_status']}):</strong> <code>{fmt_val(diag['energy_loss']['raw_counterfactual_loss_impact'], 2)}</code></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("**Detailed Root-Cause Table (All 7 Candidates, Rule Evidence & Granger Tests)**")
    show_ranks = ev_ranks[
        [
            "rank",
            "cause",
            "signature_score",
            "granger_available",
            "granger_evidence",
            "final_score",
            "n_rules_satisfied",
            "n_rules_applicable",
            "supporting_physical_evidence",
        ]
    ]
    st.dataframe(show_ranks, hide_index=True, width="stretch")

    st.markdown("**7-Signal Event Fingerprint (vs Clean Training Baselines)**")
    st.dataframe(build_signal_fingerprint_table(fp_row), hide_index=True, width="stretch")


def render_page5_confidence_counterfactual(selected_event_id: str) -> None:
    st.subheader("Page 5 – Confidence Estimation & Counterfactual Validation")
    st.info(
        "**Important Scientific Note:** Confidence scores (`Confidence_orig` and `Confidence_alt`) are weighted heuristic "
        "composite indices on `[0, 1]` combining stability, counterfactual explained fraction, and ranking margin — **they are "
        "NOT calibrated posterior probabilities**. Circular counterfactual restorations (`VALID_CIRCULAR`, `VALID_CIRCULAR_SENSOR`) "
        "act as accounting consistency checks rather than independent causal proof."
    )
    try:
        diagnoses = load_diagnoses_cached(str(RESULTS_DIR / "diagnoses.json"))["diagnoses"]
        cf_df = load_csv_cached(str(RESULTS_DIR / "counterfactual_results.csv"))
        cf_metrics = load_csv_cached(str(RESULTS_DIR / "counterfactual_metrics.csv"))
        cal_df = load_csv_cached(str(RESULTS_DIR / "calibration_results.csv"))
        stab_df = load_csv_cached(str(RESULTS_DIR / "stability_experiments.csv"))
    except Exception as exc:
        _show_missing_error(exc)
        return

    diag = next(d for d in diagnoses if d["event_id"] == selected_event_id)
    cf_row = cf_df[cf_df["event_id"] == selected_event_id].iloc[0]
    cal_row = cal_df[(cal_df["record_type"] == "event_audit") & (cal_df["event_id"] == selected_event_id)].iloc[0]
    ev_stab = stab_df[stab_df["event_id"] == selected_event_id]
    ev_audit = cal_df[cal_df["record_type"] == "event_audit"].copy()

    render_event_full_summary_header(diag, cal_row)

    # Selected Event Confidence & Counterfactual Metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    render_kpi_card(
        c1,
        "Original Confidence",
        fmt_val(diag["confidence_score"]),
        f"Status: {diag['final_status']}",
    )
    render_kpi_card(
        c2,
        "Alternative Confidence",
        fmt_val(cal_row["alt_confidence"]),
        f"Alt Status: {cal_row['alt_status']}",
    )
    render_kpi_card(
        c3,
        "Stability (20 Runs)",
        f"{diag['ranking_stability']:.2f}",
        f"{diag['stability_experiments_summary']['n_retained_top1']}/20 retained {diag['top1_cause']}",
    )
    render_kpi_card(
        c4,
        "Explained Fraction",
        fmt_val(diag["explained_fraction"]),
        f"Status: {cf_row['counterfactual_validation_status']}",
    )
    render_kpi_card(
        c5,
        "Normalized Margin",
        f"{diag['normalized_ranking_margin']:.4f}",
        f"Conformal abnormal (>Q90=14.41%): {diag['conformal_abnormality']['is_clearly_abnormal']}",
    )

    # Evidence classification alert for selected event
    is_circ = bool(cal_row["is_circular_counterfactual"])
    cf_avail = bool(cf_row["counterfactual_available"])
    if not cf_avail:
        st.warning(
            f"**Evidence Class: UNAVAILABLE (`{cf_row['counterfactual_validation_status']}`)** — Missing counterfactual "
            "validation prevents assigning numeric confidence; status is strictly set to `UNKNOWN / NEEDS INVESTIGATION`."
        )
    elif is_circ:
        st.markdown(
            f"""
            <div class="pv-warn-box">
              <strong>Evidence Class: CIRCULAR CONSISTENCY ONLY (<code>{cf_row['counterfactual_validation_status']}</code>)</strong> —
              Restoring this signal algebraically forces <code>explained_fraction = 1.0</code>.
              Under the audited circular-aware score <code>(0.4/0.7)*Stability + (0.3/0.7)*Margin</code>,
              heuristic confidence shifts from <code>{fmt_val(cal_row['orig_confidence'])} ({cal_row['orig_status']})</code>
              to <code>{fmt_val(cal_row['alt_confidence'])} ({cal_row['alt_status']})</code>.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.success(
            f"**Evidence Class: INDEPENDENT NON-CIRCULAR (`{cf_row['counterfactual_validation_status']}`)** — "
            "Counterfactual AC/DC restoration preserves measured DC power independently of expected DC power."
        )

    col_cf, col_cohort = st.columns([1.05, 1.15])
    with col_cf:
        st.markdown(f"**Counterfactual Restoration Audit (`{selected_event_id}`)**")
        cf_detail = pd.DataFrame(
            [
                {"Field": "Top-1 Cause Tested", "Value": str(cf_row["top_ranked_cause"])},
                {"Field": "Restoration Method", "Value": str(cf_row["baseline_method"])},
                {"Field": "Clean Training Baseline Value", "Value": fmt_val(cf_row["baseline_value"], 6)},
                {"Field": "Actual Power (raw unit)", "Value": fmt_val(cf_row["actual_power"], 2)},
                {"Field": "Expected Power (raw unit)", "Value": fmt_val(cf_row["expected_power"], 2)},
                {"Field": "Counterfactual Power (raw unit)", "Value": fmt_val(cf_row["counterfactual_power"], 2)},
                {"Field": "Observed Power Loss (P_exp - P_act)", "Value": fmt_val(cf_row["observed_power_loss"], 2)},
                {"Field": "Explained Fraction [0-1]", "Value": fmt_val(cf_row["explained_fraction"], 4)},
                {"Field": "Conformal Mean |Residual|", "Value": f"{diag['conformal_abnormality']['event_mean_abs_residual_pct']:.2f}% (Q90={diag['conformal_abnormality']['q90_threshold_abs_residual_pct']:.2f}%)"},
                {"Field": "Limitations", "Value": str(cf_row["limitations"])},
            ]
        )
        st.dataframe(cf_detail, hide_index=True, width="stretch")

    with col_cohort:
        st.markdown("**All 32 Consensus Events: Evidence Separation & Score Shift**")
        cf_ind = cf_metrics[cf_metrics["row_type"] == "independence_summary"][
            ["independence_category", "n_events", "n_matched_ge50pct", "n_baseline_only", "mean_explained_fraction", "min_explained_fraction", "max_explained_fraction"]
        ]
        st.dataframe(cf_ind, hide_index=True, width="stretch")

        fig, ax = plt.subplots(figsize=(7.6, 3.6))
        ev_plot = ev_audit.copy()
        colors = [
            SLATE
            if pd.isna(r["orig_confidence"])
            else (AMBER if bool(r["is_circular_counterfactual"]) else GREEN_TEAL)
            for _, r in ev_plot.iterrows()
        ]
        ax.scatter(
            ev_plot["orig_confidence"].fillna(-0.05),
            ev_plot["alt_confidence"].fillna(-0.05),
            c=colors,
            s=48,
            edgecolor="#1A1A1A",
            linewidth=0.6,
            alpha=0.9,
        )
        ax.plot([0, 1], [0, 1], linestyle="--", color="#555555", linewidth=0.9, label="Orig = Alt")
        ax.axhline(0.60, color=GREEN_TEAL, linestyle=":", linewidth=0.8)
        ax.axvline(0.60, color=GREEN_TEAL, linestyle=":", linewidth=0.8)
        sel_x = -0.05 if pd.isna(cal_row["orig_confidence"]) else float(cal_row["orig_confidence"])
        sel_y = -0.05 if pd.isna(cal_row["alt_confidence"]) else float(cal_row["alt_confidence"])
        ax.scatter([sel_x], [sel_y], s=140, facecolor="none", edgecolor=ACCENT_RED, linewidth=2.2, label=f"Selected ({selected_event_id})")
        ax.set_xlim(-0.10, 0.95)
        ax.set_ylim(-0.10, 0.95)
        ax.set_xlabel("Original Confidence [0-1; -0.05 = NA]")
        ax.set_ylabel("Alternative Confidence [0-1; -0.05 = NA]")
        ax.set_title("Orig vs Alt Heuristic Confidence (Teal=Indep, Amber=Circular, Grey=NA)", loc="left")
        ax.legend(loc="lower right", fontsize=8.0)
        fig.subplots_adjust(left=0.11, right=0.90, top=0.93, bottom=0.10)
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    with st.expander(f"Audit 20 Stability Perturbation Experiments & Complete 32-Event Confidence Table"):
        st.markdown(f"**20 Perturbation Runs for `{selected_event_id}` (`stability_experiments.csv`)**")
        st.dataframe(
            ev_stab[["run_id", "window_shift_minutes", "original_top1_cause", "perturbed_top1_cause", "retained_top1", "perturbed_top1_score", "perturbed_top2_cause"]],
            hide_index=True,
            width="stretch",
        )
        st.markdown("**All 32 Consensus Events Confidence & Status Summary (`UNKNOWN / NEEDS INVESTIGATION` preserved)**")
        st.dataframe(
            ev_audit[
                [
                    "event_id",
                    "event_class",
                    "matched_ge50pct",
                    "top1_cause",
                    "counterfactual_validation_status",
                    "is_circular_counterfactual",
                    "stability",
                    "explained_fraction",
                    "normalized_margin",
                    "orig_confidence",
                    "orig_status",
                    "alt_confidence",
                    "alt_status",
                    "status_changed",
                ]
            ],
            hide_index=True,
            width="stretch",
        )


def render_page6_evaluation_ablation() -> None:
    st.subheader("Page 6 – Evaluation Framework, Ablation Study & Calibration Results")
    st.markdown(
        """
        <div class="pv-warn-box">
          <strong>Scientific Scope Notice:</strong> All precision/recall, event-matching, attribution accuracy, ablation, and
          calibration metrics below evaluate <strong>70 synthetic fault injection windows</strong> (10 per category) using strict
          1-to-1 matching (&gt;= 50% temporal overlap). Five categories had <strong>0/10 matched consensus events</strong> and remain
          explicitly marked <code>NA</code>. Real-world diagnostic accuracy is not claimed from synthetic perturbations.
        </div>
        """,
        unsafe_allow_html=True,
    )
    try:
        det_m = load_csv_cached(str(RESULTS_DIR / "detection_metrics.csv"))
        attr_m = load_csv_cached(str(RESULTS_DIR / "attribution_metrics.csv"))
        abl_df = load_csv_cached(str(RESULTS_DIR / "ablation_results.csv"))
        cal_df = load_csv_cached(str(RESULTS_DIR / "calibration_results.csv"))
    except Exception as exc:
        _show_missing_error(exc)
        return

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Detection Metrics & Per-Category",
            "Root-Cause Attribution (n=11)",
            "Detection & Attribution Ablation",
            "Confidence Calibration & UNKNOWN",
        ]
    )

    with tab1:
        st.markdown("**Overall Observation-Level & Event-Level Detection Metrics (14,872 valid test obs; Group 14,738; 70 injections; 14 test days)**")
        cons_ov = det_m[(det_m["row_type"] == "overall") & (det_m["detector"] == "consensus")].iloc[0]
        d1, d2, d3, d4 = st.columns(4)
        render_kpi_card(d1, "Consensus Obs P / R / F1", f"{cons_ov['obs_precision']:.3f} / {cons_ov['obs_recall']:.3f} / {cons_ov['obs_f1']:.3f}", "n=14,872 valid test rows")
        render_kpi_card(d2, "Consensus Event Coverage", f"{cons_ov['event_detection_rate']*100:.1f}% ({int(cons_ov['n_matched_1to1'])}/70)", "Strict 1-to-1 >=50% overlap")
        render_kpi_card(d3, "Consensus Detection Delay", f"{cons_ov['median_detection_delay_min']:.1f}m med", f"Mean: {cons_ov['mean_detection_delay_min']:.2f}m (n=11 matched)")
        render_kpi_card(d4, "Unmatched Proxy Rate", f"{cons_ov['unmatched_events_per_day_proxy']:.3f} / day", f"{int(cons_ov['n_unmatched_new_events'])} unmatched / 14 days")
        st.dataframe(det_m[det_m["row_type"] == "overall"], hide_index=True, width="stretch")
        st.markdown("**Per-Category Consensus Detection Results (each category has 10 injections)**")
        st.dataframe(det_m[(det_m["row_type"] == "per_category") & (det_m["detector"] == "consensus")], hide_index=True, width="stretch")

    with tab2:
        st.markdown("**Attribution Top-1 & Top-2 Accuracy (Denominator: n=11 matched consensus events / 70 total = 15.7% coverage; 0-match categories preserved as NA)**")
        st.dataframe(attr_m, hide_index=True, width="stretch")

    with tab3:
        st.markdown("**Detection Ablation (4 Primary Configurations + Group Benchmark Supplementary Comparison)**")
        det_abl = abl_df[(abl_df["ablation_track"] == "detection") & (abl_df["fault_category"] == "ALL")][
            [
                "config_role",
                "configuration",
                "n_obs_evaluated",
                "obs_precision",
                "obs_recall",
                "obs_f1",
                "n_total_injections",
                "n_matched_events",
                "event_detection_rate",
                "median_detection_delay_min",
                "unmatched_events_per_day_proxy",
            ]
        ]
        st.dataframe(det_abl, hide_index=True, width="stretch")

        st.markdown("**Attribution Ablation (Signature-only vs Signature+Granger vs Deterministic Random Baseline: seed=42, 1,000 trials)**")
        attr_abl = abl_df[abl_df["ablation_track"] == "attribution"][
            [
                "configuration",
                "fault_category",
                "n_total_injections",
                "n_matched_events",
                "attribution_coverage",
                "top1_accuracy",
                "top1_accuracy_std",
                "top2_accuracy",
                "top2_accuracy_std",
                "notes",
            ]
        ]
        st.dataframe(attr_abl, hide_index=True, width="stretch")

    with tab4:
        st.markdown("**Overall Calibration Metrics on Matched Population (`n = 11` only; heuristic composite score, NOT calibrated probability)**")
        cal_ov = cal_df[cal_df["record_type"] == "overall_summary"][
            [
                "confidence_variant",
                "n_all_events",
                "n_matched_evaluated",
                "n_top1_correct",
                "observed_top1_accuracy",
                "mean_confidence",
                "ece",
                "brier_score",
                "notes",
            ]
        ]
        orig_row = cal_ov[cal_ov["confidence_variant"] == "original"].iloc[0]
        alt_row = cal_ov[cal_ov["confidence_variant"] == "alternative_circular_aware"].iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        render_kpi_card(c1, "Orig ECE (5-bin, n=11)", f"{orig_row['ece']:.4f}", f"Mean conf: {orig_row['mean_confidence']:.4f}")
        render_kpi_card(c2, "Orig Brier Score (n=11)", f"{orig_row['brier_score']:.4f}", f"Obs Top-1 Acc: {orig_row['observed_top1_accuracy']:.4f} (9/11)")
        render_kpi_card(c3, "Alt ECE (5-bin, n=11)", f"{alt_row['ece']:.4f}", f"Mean conf: {alt_row['mean_confidence']:.4f}")
        render_kpi_card(c4, "Alt Brier Score (n=11)", f"{alt_row['brier_score']:.4f}", "Circular-aware renormalized score")
        st.dataframe(cal_ov, hide_index=True, width="stretch")

        col_b, col_u = st.columns([1.2, 1.0])
        with col_b:
            st.markdown("**5-Bin Calibration Table (`5_equal_width_0.2`) with Sample Counts**")
            bins_5 = cal_df[(cal_df["record_type"] == "calibration_bin") & (cal_df["bin_scheme"] == "5_equal_width_0.2")][
                ["confidence_variant", "bin_label", "n_matched_evaluated", "n_top1_correct", "observed_top1_accuracy", "mean_confidence", "abs_calibration_gap", "event_ids"]
            ]
            st.dataframe(bins_5, hide_index=True, width="stretch")
        with col_u:
            st.markdown("**Decision Status & `UNKNOWN` Analysis (All 32 vs Matched n=11)**")
            dec_sum = cal_df[cal_df["record_type"] == "decision_class_summary"][
                ["confidence_variant", "decision_class", "n_all_events", "n_valid_confidence", "n_matched_evaluated", "n_top1_correct", "observed_top1_accuracy", "median_confidence"]
            ]
            st.dataframe(dec_sum, hide_index=True, width="stretch")


def render_page7_visualizations() -> None:
    st.subheader("Page 7 – Scientific Visualizations (Phase 3 Step 4 Outputs)")
    try:
        desc_text = load_text_cached(str(RESULTS_DIR / "figure_descriptions.txt"))
    except Exception:
        desc_text = ""

    fig_specs = (
        (
            "Figure 1 – PV Power and Environmental Conditions",
            FIGURES_DIR / "fig1_pv_power_environment.png",
            "Clean training (20d) vs injected test (14d) plant AC power, irradiance, and module temperature aligned with 57 baseline events, 32 consensus detections, and 70 fault injections. Note: raw plant power units are unverified (W vs kW).",
        ),
        (
            "Figure 2 – Anomaly Detection Comparison",
            FIGURES_DIR / "fig2_detection_comparison.png",
            "Observation-level precision/recall/F1 (n=14,872; Group n=14,738), event-level >=50% 1-to-1 coverage across 70 injections (max 11/70 = 15.7% for consensus), and unmatched-events-per-day operational proxy.",
        ),
        (
            "Figure 3 – Root-Cause Attribution & Coverage",
            FIGURES_DIR / "fig3_rootcause_attribution.png",
            "Top-1/Top-2 accuracy on n=11 matched consensus events (15.7% coverage), explicit NA display for all 5 zero-match categories, comparison of Signature-only vs Signature+Granger vs Random Baseline (seed=42, 1k trials), and all-32 predicted ranking distribution.",
        ),
        (
            "Figure 4 – Heuristic Confidence & Counterfactual Analysis",
            FIGURES_DIR / "fig4_confidence_counterfactual.png",
            "Original vs circular-aware alternative confidence distribution (including n=5 NA events), HIGH/MEDIUM/UNKNOWN decision shifts, separation of independent (n=18) vs circular (n=9) vs unavailable (n=5) counterfactuals, and n=11 reliability bins.",
        ),
    )

    view_mode = st.radio("Figure Display Mode", options=["Stacked High-Resolution View", "Tabbed View"], horizontal=True)
    if view_mode == "Stacked High-Resolution View":
        for title, fpath, cap in fig_specs:
            st.markdown(f"**{title}**")
            if fpath.exists():
                st.image(str(fpath), caption=cap, width="stretch")
            else:
                st.error(f"Missing figure file: {fpath}")
            st.divider()
    else:
        tabs = st.tabs([s[0].split(" – ")[0] for s in fig_specs])
        for tab, (title, fpath, cap) in zip(tabs, fig_specs):
            with tab:
                st.markdown(f"**{title}**")
                if fpath.exists():
                    st.image(str(fpath), caption=cap, width="stretch")
                else:
                    st.error(f"Missing figure file: {fpath}")

    if desc_text:
        with st.expander("Full Scientific Figure Documentation (`results/figure_descriptions.txt`)"):
            st.code(desc_text, language="text")


# ---------------------------------------------------------------------------
# Main Application Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    apply_scientific_theme()

    # Fixed scientific title & subtitle
    st.markdown(
        """
        <div class="pv-header">
          <p class="pv-title">PV-RCA – Intelligent Solar Power Fault Detection and Root-Cause Attribution</p>
          <p class="pv-subtitle">Uncertainty-Aware Root-Cause Attribution of Anomalous Solar PV Power Events.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Navigation & Shared Event Selector
    st.sidebar.markdown("## Navigation")
    selected_page = st.sidebar.radio("Dashboard Page", options=list(PAGES), index=0)

    event_ids: list[str] = []
    try:
        ev_df = load_csv_cached(str(DATA_INJ_DIR / "injected_events.csv"))
        event_ids = sorted(ev_df["event_id"].astype(str).tolist())
    except Exception:
        event_ids = []

    st.sidebar.markdown("---")
    st.sidebar.markdown("## Event Inspection Selector")
    if event_ids:
        selected_event_id = st.sidebar.selectbox(
            "Inspect Consensus Event (Pages 4 & 5)",
            options=event_ids,
            index=0,
        )
    else:
        selected_event_id = ""
        st.sidebar.warning("No consensus events found (`injected_events.csv` missing).")

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "Read-only research dashboard displaying saved Phase 1, Phase 2, and Phase 3 pipeline artifacts. "
        "Synthetic fault evaluation covers 70 injected windows (15.7% consensus event coverage)."
    )

    if selected_page == PAGES[0]:
        render_page1_overview()
    elif selected_page == PAGES[1]:
        render_page2_data_exploration()
    elif selected_page == PAGES[2]:
        render_page3_anomaly_detection()
    elif selected_page == PAGES[3]:
        if selected_event_id:
            render_page4_rootcause(selected_event_id)
        else:
            st.error("Event data unavailable (`injected_events.csv` missing).")
    elif selected_page == PAGES[4]:
        if selected_event_id:
            render_page5_confidence_counterfactual(selected_event_id)
        else:
            st.error("Event data unavailable (`injected_events.csv` missing).")
    elif selected_page == PAGES[5]:
        render_page6_evaluation_ablation()
    elif selected_page == PAGES[6]:
        render_page7_visualizations()


if __name__ == "__main__":
    main()
