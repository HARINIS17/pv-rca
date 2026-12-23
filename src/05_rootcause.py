"""Phase 2 - Step 4: Photovoltaic Knowledge Graph and Root-Cause Ranking.

Builds a NetworkX-based photovoltaic knowledge graph capturing physical signal
dependencies and cause-to-signal relationships, evaluates explainable physical
signature rules on all 32 event fingerprints (results/fingerprints.csv), tests
temporal Granger causality over [start_time - 1h, end_time] via statsmodels,
and combines evidence into a deterministic ranking across all seven fault causes.

Strictly label-free: never reads test_set_labels.csv or injected_test_data.csv
label columns (is_injected, injected_injection_id, injected_fault_type).

Saves:
  - results/knowledge_graph.graphml
  - results/ranked_causes.csv
  - results/rootcause_summary.txt
  - results/rootcause_validation.txt
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import sys
import networkx as nx
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests


CAUSES: tuple[str, ...] = (
    "Soiling",
    "Partial_Shading",
    "Inverter_Fault",
    "String_Module_Degradation",
    "Sensor_Fault",
    "Grid_Curtailment",
    "Environmental_Transient",
)

FORBIDDEN_LABEL_COLUMNS = frozenset(
    {"is_injected", "injected_injection_id", "injected_fault_type", "injection_id", "fault_type"}
)

GRANGER_PREDICTORS: dict[str, str] = {
    "module_temp": "module_temp",
    "irradiance": "irradiation_injected",
    "ac_dc_ratio": "ac_dc_ratio_injected",
}

CAUSE_TO_GRANGER_WEIGHTS: dict[str, dict[str, float]] = {
    "Soiling": {"irradiance": 1.00},
    "Partial_Shading": {"irradiance": 1.00},
    "Inverter_Fault": {"ac_dc_ratio": 0.80, "module_temp": 0.20},
    "String_Module_Degradation": {"module_temp": 0.70, "irradiance": 0.30},
    "Sensor_Fault": {"irradiance": 0.70, "module_temp": 0.30},
    "Grid_Curtailment": {"ac_dc_ratio": 1.00},
    "Environmental_Transient": {"irradiance": 0.60, "module_temp": 0.40},
}


@dataclass(frozen=True)
class RootCauseConfig:
    """Configurable paths and deterministic thresholds for Phase 2 Step 4."""

    project_root: Path = Path(__file__).resolve().parent.parent
    granger_pre_window_minutes: int = 60
    granger_max_lag: int = 4
    granger_alpha: float = 0.05
    granger_min_residual_df: int = 4
    signature_weight: float = 0.70
    granger_weight: float = 0.30

    @property
    def fingerprints_path(self) -> Path:
        return self.project_root / "results" / "fingerprints.csv"

    @property
    def injected_flags_path(self) -> Path:
        return self.project_root / "data" / "injected" / "injected_detector_flags.csv"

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
    def injected_events_path(self) -> Path:
        return self.project_root / "data" / "injected" / "injected_events.csv"

    @property
    def fingerprint_summary_path(self) -> Path:
        return self.project_root / "results" / "fingerprint_summary.txt"

    @property
    def fingerprint_validation_path(self) -> Path:
        return self.project_root / "results" / "fingerprint_validation.txt"

    @property
    def out_graph_path(self) -> Path:
        return self.project_root / "results" / "knowledge_graph.graphml"

    @property
    def out_ranked_path(self) -> Path:
        return self.project_root / "results" / "ranked_causes.csv"

    @property
    def out_summary_path(self) -> Path:
        return self.project_root / "results" / "rootcause_summary.txt"

    @property
    def out_validation_path(self) -> Path:
        return self.project_root / "results" / "rootcause_validation.txt"


def sha256_file(path: Path) -> str:
    """Return SHA-256 hex digest of a file without parsing its contents."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_no_label_columns(df: pd.DataFrame, source_name: str) -> None:
    """Ensure no ground-truth injection label columns exist in loaded data."""
    found = FORBIDDEN_LABEL_COLUMNS.intersection(df.columns)
    if found:
        raise ValueError(
            f"Forbidden ground-truth label columns found in {source_name}: {sorted(found)}"
        )


def build_knowledge_graph() -> nx.DiGraph:
    """Build the PV physical dependency and cause-to-signal directed knowledge graph."""
    g = nx.DiGraph(name="PV_RCA_Knowledge_Graph")

    # Physical signal & component nodes
    signal_nodes = [
        ("Irradiance", "signal", "Solar irradiance incident on plane of array"),
        ("Module_Temperature", "signal", "PV module cell/backsheet temperature"),
        ("DC_Power", "signal", "Scaled DC array output power"),
        ("AC_Power", "signal", "Inverter AC output power"),
        ("Performance_Ratio", "signal", "AC power normalized by irradiance-temperature expected DC"),
        ("Inverter", "component", "DC-to-AC power conversion and MPPT subsystem"),
    ]
    for node_id, ntype, desc in signal_nodes:
        g.add_node(node_id, node_type=ntype, description=desc)

    # Fault cause nodes with physical signatures, associated signals, and recommended actions
    cause_metadata: dict[str, tuple[str, str, str]] = {
        "Soiling": (
            "Mild-to-moderate sustained DC+AC reduction, negative PR & residual, normal AC/DC ratio, low volatility, non-zero min DC",
            "DC_Power;AC_Power;Performance_Ratio",
            "Schedule panel surface cleaning/washing and inspect for dust, pollen, or bird-dropping accumulation.",
        ),
        "Partial_Shading": (
            "Moderate-to-deep local DC+AC drop, negative PR & residual, normal AC/DC ratio, step/transient shape, non-curtailed",
            "DC_Power;AC_Power;Performance_Ratio",
            "Inspect array around affected inverter for tree/structure shadows, nearby obstructions, or bypass-diode activation.",
        ),
        "Inverter_Fault": (
            "Either AC/DC conversion collapse without flat clipping OR full inverter trip (DC=0, AC=0) with deep negative residual",
            "Inverter;AC_Power;DC_Power;Performance_Ratio",
            "Inspect inverter fault/trip logs, DC/AC breakers, MPPT stage, and IGBT thermal protection; reset or service inverter.",
        ),
        "String_Module_Degradation": (
            "Sustained step/gradual DC+AC deficit across multiple intervals, negative PR & residual, normal AC/DC ratio, low recovery",
            "DC_Power;AC_Power;Performance_Ratio",
            "Perform string-level IV-curve/Voc/Isc testing, check combiner fuses and MC4 connectors, and inspect modules for PID/hotspots.",
        ),
        "Sensor_Fault": (
            "Irradiance/temperature sensor bias causing apparent PR & residual shift opposite to sensor offset while DC & AC remain near baseline",
            "Irradiance;Module_Temperature;Performance_Ratio",
            "Inspect, clean, and recalibrate irradiance pyranometer and module temperature sensor; cross-check against reference irradiance.",
        ),
        "Grid_Curtailment": (
            "Flat AC power ceiling cap, sharp AC/DC ratio drop, negative PR, normal/high DC power, normal DC physics residual",
            "Inverter;AC_Power;Performance_Ratio",
            "Verify utility/SCADA active power export limit setpoints, grid curtailment logs, and inverter power-export caps.",
        ),
        "Environmental_Transient": (
            "Brief weather-driven swing with irradiance/temp shift, co-moving DC & AC (normal AC/DC), high ramp/variability, rapid recovery",
            "Irradiance;Module_Temperature;DC_Power;AC_Power;Performance_Ratio",
            "No hardware maintenance required; monitor subsequent intervals to confirm return to irradiance-coupled baseline.",
        ),
    }
    for cause in CAUSES:
        sig_desc, assoc_sigs, rec_action = cause_metadata[cause]
        g.add_node(
            cause,
            node_type="fault_cause",
            cause_signature=sig_desc,
            associated_signals=assoc_sigs,
            recommended_action=rec_action,
        )

    # Directed physical dependency edges
    physical_edges = [
        ("Irradiance", "DC_Power", "drives_generation", "Incident irradiance drives photovoltaic current and DC power"),
        ("Module_Temperature", "DC_Power", "thermal_derating", "Higher module temperature lowers Voc and DC power (gamma=-0.004/C)"),
        ("Irradiance", "Module_Temperature", "solar_heating", "Higher irradiance increases module thermal load"),
        ("DC_Power", "Inverter", "feeds_conversion", "DC array feeds inverter MPPT stage"),
        ("Inverter", "AC_Power", "converts_to_ac", "Inverter converts DC input to grid-synchronized AC output"),
        ("DC_Power", "AC_Power", "dc_ac_coupling", "Normal AC power scales tightly with DC power (AC/DC ~0.978)"),
        ("AC_Power", "Performance_Ratio", "determines_pr", "Performance ratio numerator is measured AC power"),
        ("Irradiance", "Performance_Ratio", "expected_baseline_reference", "Irradiance defines expected_dc denominator of PR"),
        ("Module_Temperature", "Performance_Ratio", "expected_temp_reference", "Module temperature adjusts expected_dc denominator of PR"),
    ]
    for src, dst, rel, mech in physical_edges:
        g.add_edge(src, dst, edge_type="physical_dependency", relationship=rel, mechanism=mech)

    # Cause-to-signal / cause-to-component edges (solar PV physics / Table 6.2 structure)
    cause_edges = [
        # Soiling
        ("Soiling", "DC_Power", "attenuates_optical_input", "negative", "Dust attenuates effective irradiance reaching PV cells"),
        ("Soiling", "AC_Power", "cascading_power_loss", "negative", "AC power drops proportionally to DC power"),
        ("Soiling", "Performance_Ratio", "degrades_pr", "negative", "Power falls below clean irradiance sensor expectation"),
        # Partial Shading
        ("Partial_Shading", "DC_Power", "local_array_shading_drop", "negative", "Localized shading reduces string/module DC current"),
        ("Partial_Shading", "AC_Power", "cascading_power_loss", "negative", "AC power tracks DC drop with normal AC/DC ratio"),
        ("Partial_Shading", "Performance_Ratio", "degrades_pr", "negative", "Measured generation drops relative to plant pyranometer"),
        # Inverter Fault
        ("Inverter_Fault", "Inverter", "subsystem_fault_or_trip", "fault", "Inverter conversion malfunction or protective trip"),
        ("Inverter_Fault", "AC_Power", "conversion_loss_or_zero", "negative", "AC output collapses or drops relative to DC input"),
        ("Inverter_Fault", "DC_Power", "conditional_trip_open_circuit", "negative_or_unchanged", "Zero DC on full trip; normal DC on AC-stage derating"),
        ("Inverter_Fault", "Performance_Ratio", "degrades_pr", "negative", "AC deficit collapses performance ratio"),
        # String / Module Degradation
        ("String_Module_Degradation", "DC_Power", "chronic_dc_string_loss", "negative", "String outage or module degradation reduces DC output"),
        ("String_Module_Degradation", "AC_Power", "cascading_power_loss", "negative", "AC power drops proportionally with normal AC/DC ratio"),
        ("String_Module_Degradation", "Performance_Ratio", "sustained_pr_deficit", "negative", "Sustained negative PR across consecutive intervals"),
        # Sensor Fault
        ("Sensor_Fault", "Irradiance", "pyranometer_bias_or_drift", "positive_or_negative", "Irradiance sensor misreads without true generation fault"),
        ("Sensor_Fault", "Module_Temperature", "co_located_weather_sensor_shift", "positive_or_negative", "Weather-station temperature offset may co-occur"),
        ("Sensor_Fault", "Performance_Ratio", "apparent_pr_distortion", "opposite_to_irradiance_bias", "Biased expected_dc creates apparent PR shift while power is normal"),
        # Grid Curtailment
        ("Grid_Curtailment", "Inverter", "active_power_limit_setpoint", "curtailed", "Grid export cap forces inverter AC clipping"),
        ("Grid_Curtailment", "AC_Power", "flat_ceiling_clipping", "negative", "AC power capped below available DC power"),
        ("Grid_Curtailment", "Performance_Ratio", "apparent_pr_reduction", "negative", "Capped AC lowers PR while DC tracks irradiance normally"),
        # Environmental Transient
        ("Environmental_Transient", "Irradiance", "rapid_cloud_ramp", "positive_or_negative", "Cloud passage alters incident irradiance rapidly"),
        ("Environmental_Transient", "Module_Temperature", "convective_or_radiative_shift", "positive_or_negative", "Transient shading/wind shifts module temperature"),
        ("Environmental_Transient", "DC_Power", "coupled_generation_swing", "tracks_irradiance", "DC power tracks weather change with high ramp rate"),
        ("Environmental_Transient", "AC_Power", "coupled_generation_swing", "tracks_irradiance", "AC power co-moves with DC power"),
        ("Environmental_Transient", "Performance_Ratio", "brief_transient_perturbation", "unchanged_or_transient", "PR remains near normal or recovers rapidly"),
    ]
    for src, dst, rel, direction, mech in cause_edges:
        g.add_edge(
            src,
            dst,
            edge_type="cause_effect",
            relationship=rel,
            expected_direction=direction,
            mechanism=mech,
        )

    return g


@dataclass(frozen=True)
class RuleEval:
    """Individual rule evaluation result for full score traceability."""

    rule_id: str
    description: str
    weight: float
    applicable: bool
    satisfaction: float
    detail: str


def _clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def evaluate_signature_rules(fp_row: pd.Series) -> dict[str, list[RuleEval]]:
    """Evaluate explicit, non-generic physical signature rules for all 7 causes."""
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
    irr_pct = float(fp_row["irradiance_pct_dev"])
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

    ac_flat_cap = (ac_span <= 5.0) and (ac_min > 0.0)
    full_trip_zero = (dc_min <= 1.0) and (ac_min <= 1.0) and (res_min <= -80.0)
    power_near_baseline = (dc_dir == "unchanged") and (ac_dir == "unchanged")

    rules: dict[str, list[RuleEval]] = {}

    # 1. Soiling: mild-to-moderate sustained DC+AC optical loss, normal AC/DC, non-zero min DC, low volatility
    rules["Soiling"] = [
        RuleEval(
            "SOIL_R1_MILD_MOD_RESIDUAL",
            "Negative residual in mild-to-moderate optical range (-28% <= res_mean <= -3%)",
            2.0,
            True,
            1.0 if (-28.0 <= res_mean <= -3.0) else (0.3 if (-45.0 <= res_mean < -28.0) else 0.0),
            f"res_mean={res_mean:.2f}%",
        ),
        RuleEval(
            "SOIL_R2_COUPLED_DC_AC_LOSS",
            "Both DC and AC power drop proportionally (DC negative, AC negative)",
            1.5,
            True,
            1.0 if (dc_dir == "negative" and ac_dir == "negative") else 0.0,
            f"dc_dir={dc_dir}, ac_dir={ac_dir}",
        ),
        RuleEval(
            "SOIL_R3_ACDC_PRESERVED",
            "AC/DC conversion ratio remains unchanged",
            1.5,
            acdc_avail,
            1.0 if acdc_dir == "unchanged" else 0.0,
            f"acdc_dir={acdc_dir}",
        ),
        RuleEval(
            "SOIL_R4_NONZERO_MIN_DC",
            "DC power remains > 0 (soiling attenuates rather than open-circuiting to zero)",
            1.5,
            True,
            1.0 if dc_min > 1.0 else 0.0,
            f"dc_min={dc_min:.2f}",
        ),
        RuleEval(
            "SOIL_R5_PERSISTENT_LOW_VOLATILITY",
            "Sustained duration >= 60m with GRADUAL drift (or mild non-recovering STEP)",
            1.5,
            True,
            (
                1.0
                if (dur >= 60.0 and shape == "GRADUAL" and recovery < 0.30)
                else (0.5 if (dur >= 60.0 and shape == "STEP" and recovery < 0.30 and res_mean >= -28.0) else 0.0)
            ),
            f"dur={dur:.0f}m, shape={shape}, rec={recovery:.2f}, res_mean={res_mean:.2f}%",
        ),
    ]

    # 2. Partial Shading: localized moderate/strong DC+AC drop, negative PR & residual, normal AC/DC, medium/short duration
    rules["Partial_Shading"] = [
        RuleEval(
            "SHAD_R1_NEG_RES_AND_PR",
            "Negative physics residual in partial-shading range (-75% < res_mean, res_abs_dev <= -15 pp) and negative PR",
            2.0,
            True,
            1.0 if (res_abs_dev <= -15.0 and pr_dir == "negative" and res_mean > -75.0) else (0.4 if (res_abs_dev <= -15.0 and pr_dir == "negative") else 0.0),
            f"res_abs_dev={res_abs_dev:.2f}, res_mean={res_mean:.2f}%, pr_dir={pr_dir}",
        ),
        RuleEval(
            "SHAD_R2_DC_AC_DROP",
            "Both DC and AC power show negative deviation (or DC drop > 10%)",
            1.5,
            True,
            1.0 if (dc_dir == "negative" and ac_dir == "negative") else (0.5 if res_mean <= -20.0 and ac_dir == "negative" else 0.0),
            f"dc_dir={dc_dir}, ac_dir={ac_dir}, dc_pct={dc_pct:.1f}%",
        ),
        RuleEval(
            "SHAD_R3_ACDC_PRESERVED",
            "AC/DC conversion ratio remains unchanged (DC-side optical occlusion)",
            1.5,
            acdc_avail,
            1.0 if acdc_dir == "unchanged" else 0.0,
            f"acdc_dir={acdc_dir}",
        ),
        RuleEval(
            "SHAD_R4_MODERATE_SHADING_RANGE",
            "Non-total shading loss (-55% <= res_mean <= -15%) with DC > 0",
            1.5,
            True,
            1.0 if (-55.0 <= res_mean <= -15.0 and dc_min > 1.0) else 0.0,
            f"res_mean={res_mean:.2f}%, dc_min={dc_min:.2f}",
        ),
        RuleEval(
            "SHAD_R5_WINDOW_SHAPE",
            "Bounded shadow window (30-120m) with STEP or TRANSIENT shape",
            1.0,
            True,
            1.0 if (dur <= 120.0 and shape in {"STEP", "TRANSIENT"}) else 0.0,
            f"dur={dur:.0f}m, shape={shape}",
        ),
    ]

    # 3. Inverter Fault: either AC/DC collapse WITHOUT flat clipping OR full inverter trip (DC=0, AC=0)
    acdc_fault_no_clip = acdc_avail and (acdc_dir == "negative") and (not ac_flat_cap)
    rules["Inverter_Fault"] = [
        RuleEval(
            "INV_R1_TRIP_OR_ACDC_FAULT",
            "Full zero-power inverter trip (DC=0 & AC=0) OR AC/DC ratio collapse without flat clipping",
            2.5,
            True,
            1.0 if (full_trip_zero or acdc_fault_no_clip) else 0.0,
            f"full_trip_zero={full_trip_zero}, acdc_fault_no_clip={acdc_fault_no_clip}",
        ),
        RuleEval(
            "INV_R2_SEVERE_POWER_LOSS",
            "Severe AC power drop (ac_pct <= -50%) or minimum AC <= 1",
            2.0,
            True,
            1.0 if (ac_pct <= -50.0 or ac_min <= 1.0) else (0.5 if ac_dir == "negative" and not ac_flat_cap else 0.0),
            f"ac_pct={ac_pct:.1f}%, ac_min={ac_min:.2f}, ac_flat_cap={ac_flat_cap}",
        ),
        RuleEval(
            "INV_R3_PR_COLLAPSE",
            "Deep performance ratio drop (pr_pct <= -50% or negative PR)",
            1.5,
            True,
            1.0 if pr_pct <= -50.0 else (0.5 if pr_dir == "negative" else 0.0),
            f"pr_pct={pr_pct:.1f}%, pr_dir={pr_dir}",
        ),
        RuleEval(
            "INV_R4_NOT_CURTAILMENT_CAP",
            "AC power is NOT flat-capped at a positive ceiling (distinguishes from grid curtailment)",
            1.5,
            True,
            0.0 if ac_flat_cap else 1.0,
            f"ac_span={ac_span:.2f}, ac_min={ac_min:.2f}",
        ),
        RuleEval(
            "INV_R5_ONSET_CONSISTENCY",
            "Onset led by AC/DC ratio or simultaneous full-power collapse",
            1.0,
            True,
            1.0 if ("ac_dc_ratio" in first_onset or (full_trip_zero and "dc_power" in first_onset)) else 0.0,
            f"first_onset={first_onset}",
        ),
    ]

    # 4. String / Module Degradation: sustained multi-point DC+AC deficit, normal AC/DC, STEP/GRADUAL, low recovery
    rules["String_Module_Degradation"] = [
        RuleEval(
            "STR_R1_DC_AC_DEFICIT",
            "Both DC and AC power drop significantly (negative direction)",
            2.0,
            True,
            1.0 if (dc_dir == "negative" and ac_dir == "negative") else 0.0,
            f"dc_dir={dc_dir}, ac_dir={ac_dir}",
        ),
        RuleEval(
            "STR_R2_NEG_RES_AND_PR",
            "Negative physics residual in partial-array range (-75% < res_mean, res_abs_dev <= -15 pp) and negative PR",
            2.0,
            True,
            1.0 if (res_abs_dev <= -15.0 and pr_dir == "negative" and res_mean > -75.0) else (0.4 if (res_abs_dev <= -15.0 and pr_dir == "negative") else 0.0),
            f"res_abs_dev={res_abs_dev:.2f}, res_mean={res_mean:.2f}%, pr_dir={pr_dir}",
        ),
        RuleEval(
            "STR_R3_ACDC_PRESERVED",
            "AC/DC conversion ratio remains unchanged (DC-array fault)",
            1.5,
            acdc_avail,
            1.0 if acdc_dir == "unchanged" else 0.0,
            f"acdc_dir={acdc_dir}",
        ),
        RuleEval(
            "STR_R4_SUSTAINED_DURATION_SHAPE",
            "Sustained duration (>= 60m, n_obs >= 4) with STEP or GRADUAL shape & low recovery (<0.35)",
            1.5,
            True,
            1.0 if (dur >= 60.0 and n_obs >= 4 and shape in {"STEP", "GRADUAL"} and recovery < 0.35) else 0.0,
            f"dur={dur:.0f}m, n_obs={n_obs}, shape={shape}, rec={recovery:.2f}",
        ),
        RuleEval(
            "STR_R5_NON_ZERO_BASELINE_FLOOR",
            "Partial DC array floor preserved (dc_min > 1.0 and res_mean > -75%, unlike full inverter trip)",
            2.0,
            True,
            1.0 if (dc_min > 1.0 and res_mean > -75.0) else 0.0,
            f"dc_min={dc_min:.2f}, res_mean={res_mean:.2f}%",
        ),
    ]

    # 5. Sensor Fault: weather sensor (irradiance/temp) deviates while actual DC & AC power stay normal, shifting apparent PR/residual oppositely
    opposite_irr_res = (
        (irr_dir == "negative" and res_dir == "positive" and pr_dir == "positive")
        or (irr_dir == "positive" and res_dir == "negative" and pr_dir == "negative")
    )
    rules["Sensor_Fault"] = [
        RuleEval(
            "SENS_R1_TRUE_POWER_UNCHANGED",
            "Actual DC and AC generation remain unchanged near baseline",
            2.5,
            True,
            1.0 if power_near_baseline else (0.4 if (abs(dc_pct) < 12.0 and abs(ac_pct) < 12.0 and acdc_dir == "unchanged") else 0.0),
            f"dc_dir={dc_dir} ({dc_pct:.1f}%), ac_dir={ac_dir} ({ac_pct:.1f}%)",
        ),
        RuleEval(
            "SENS_R2_WEATHER_SENSOR_DEV",
            "Irradiance and/or module temperature deviates significantly from baseline",
            2.0,
            True,
            1.0 if (irr_dir != "unchanged" and temp_dir != "unchanged") else (0.7 if (irr_dir != "unchanged" or temp_dir != "unchanged") else 0.0),
            f"irr_dir={irr_dir} ({irr_pct:.1f}%), temp_dir={temp_dir}",
        ),
        RuleEval(
            "SENS_R3_OPPOSITE_PR_RES_SHIFT",
            "Apparent PR & residual shift opposite to irradiance sensor deviation",
            2.0,
            True,
            1.0 if opposite_irr_res else 0.0,
            f"irr_dir={irr_dir}, res_dir={res_dir}, pr_dir={pr_dir}",
        ),
        RuleEval(
            "SENS_R4_ACDC_PRESERVED",
            "AC/DC conversion ratio remains unchanged",
            1.5,
            acdc_avail,
            1.0 if acdc_dir == "unchanged" else 0.0,
            f"acdc_dir={acdc_dir}",
        ),
    ]

    # 6. Grid Curtailment: flat AC ceiling cap, AC/DC ratio drops sharply, PR drops, DC power & DC residual remain normal/high
    rules["Grid_Curtailment"] = [
        RuleEval(
            "CURT_R1_ACDC_COLLAPSE",
            "AC/DC ratio drops strongly (negative, <= -10%)",
            2.5,
            acdc_avail,
            1.0 if (acdc_dir == "negative" and acdc_pct <= -10.0) else 0.0,
            f"acdc_dir={acdc_dir}, acdc_pct={acdc_pct:.1f}%" if acdc_avail else "acdc=NA",
        ),
        RuleEval(
            "CURT_R2_DC_UNAFFECTED",
            "DC power remains positive/normal (not negative) with dc_min > 1",
            2.0,
            True,
            1.0 if (dc_dir in {"positive", "unchanged"} and dc_min > 1.0) else 0.0,
            f"dc_dir={dc_dir}, dc_min={dc_min:.2f}",
        ),
        RuleEval(
            "CURT_R3_NORMAL_DC_RESIDUAL",
            "Irradiance-to-DC consistency remains near normal (|res_mean| <= 10%)",
            1.5,
            True,
            1.0 if abs(res_mean) <= 10.0 else (0.4 if abs(res_mean) <= 18.0 else 0.0),
            f"res_mean={res_mean:.2f}%",
        ),
        RuleEval(
            "CURT_R4_FLAT_AC_CAP",
            "AC power exhibits flat curtailment ceiling (ac_max - ac_min <= 5.0 and ac_min > 0)",
            2.0,
            True,
            1.0 if ac_flat_cap else (0.3 if ac_dir == "negative" and dc_dir != "negative" else 0.0),
            f"ac_min={ac_min:.2f}, ac_max={ac_max:.2f}, ac_span={ac_span:.2f}",
        ),
        RuleEval(
            "CURT_R5_ONSET_ACDC_PR",
            "Onset led simultaneously by ac_dc_ratio + performance_ratio",
            1.0,
            True,
            1.0 if ("ac_dc_ratio" in first_onset and "performance_ratio" in first_onset) else 0.0,
            f"first_onset={first_onset}",
        ),
    ]

    # 7. Environmental Transient: short/transient shape, weather shift/variability, coupled DC & AC, high ramp/recovery
    rules["Environmental_Transient"] = [
        RuleEval(
            "ENV_R1_TRANSIENT_OR_SHORT",
            "TRANSIENT shape or high recovery (>= 0.30) or short duration (<= 45m)",
            2.0,
            True,
            1.0 if (shape == "TRANSIENT" or recovery >= 0.30) else (0.6 if dur <= 45.0 else 0.0),
            f"shape={shape}, rec={recovery:.2f}, dur={dur:.0f}m",
        ),
        RuleEval(
            "ENV_R2_WEATHER_SHIFT_OR_CV",
            "Irradiance/temp deviation or high irradiance variability (irr_cv >= 0.15)",
            2.0,
            True,
            1.0 if ((irr_dir != "unchanged" or temp_dir != "unchanged") and irr_cv >= 0.10) else (0.6 if (irr_dir != "unchanged" or temp_dir != "unchanged" or irr_cv >= 0.15) else 0.0),
            f"irr_dir={irr_dir}, temp_dir={temp_dir}, irr_cv={irr_cv:.3f}",
        ),
        RuleEval(
            "ENV_R3_COUPLED_GENERATION_RAMP",
            "AC/DC ratio unchanged and DC power co-moves with high ramp activity (not flat uncoupled power)",
            1.5,
            acdc_avail,
            1.0 if (acdc_dir == "unchanged" and not power_near_baseline and ramp_abs_max >= 500.0) else (0.4 if (acdc_dir == "unchanged" and abs(res_mean) < 10.0) else 0.0),
            f"acdc_dir={acdc_dir}, dc_dir={dc_dir}, ramp_abs_max={ramp_abs_max:.1f}",
        ),
        RuleEval(
            "ENV_R4_NOT_DEEP_FAULT_OUTAGE",
            "Not a deep outage and not an opposite sensor-bias shift (res_mean > -30%, dc_min > 1, not opposite_irr_res)",
            1.5,
            True,
            1.0 if (res_mean > -30.0 and dc_min > 1.0 and not opposite_irr_res) else 0.0,
            f"res_mean={res_mean:.2f}%, dc_min={dc_min:.2f}, opposite_irr_res={opposite_irr_res}",
        ),
        RuleEval(
            "ENV_R5_WEATHER_OR_TEMP_ONSET",
            "Weather/temp participates in early onset or slope magnitude >= 20%/hr",
            1.0,
            True,
            1.0 if ("module_temp" in first_onset or "irradiance" in first_onset or slope_abs >= 20.0) else 0.0,
            f"first_onset={first_onset}, |slope|={slope_abs:.1f}/hr",
        ),
    ]

    return rules


def run_event_granger_tests(
    fp_row: pd.Series,
    flags_df: pd.DataFrame,
    cfg: RootCauseConfig,
) -> dict[str, dict[str, object]]:
    """Run statsmodels Granger causality tests over [start_time - 1h, end_time]."""
    w_start = pd.Timestamp(fp_row["start_time"]) - pd.Timedelta(minutes=cfg.granger_pre_window_minutes)
    w_end = pd.Timestamp(fp_row["end_time"])

    window_df = flags_df[
        (flags_df["inverter_id"] == fp_row["inverter_id"])
        & (flags_df["timestamp"] >= w_start)
        & (flags_df["timestamp"] <= w_end)
        & (flags_df["is_valid_physics_injected"].astype(bool))
    ].sort_values("timestamp")

    results: dict[str, dict[str, object]] = {}
    for pred_name, pred_col in GRANGER_PREDICTORS.items():
        pair = window_df[["residual_pct_injected", pred_col]].dropna()
        n_obs = int(len(pair))
        max_feasible_lag = min(
            cfg.granger_max_lag,
            max(0, (n_obs - cfg.granger_min_residual_df - 1) // 3),
        )

        if max_feasible_lag < 1:
            results[pred_name] = {
                "available": False,
                "n_obs": n_obs,
                "max_lag_tested": 0,
                "selected_lag": pd.NA,
                "p_value": np.nan,
                "significant": False,
                "score": np.nan,
                "reason": f"insufficient_observations (n={n_obs} < {3 + cfg.granger_min_residual_df + 1} for lag>=1)",
            }
            continue

        y_vals = pair["residual_pct_injected"].to_numpy(dtype=float)
        x_vals = pair[pred_col].to_numpy(dtype=float)
        if np.std(y_vals) < 1e-8 or np.std(x_vals) < 1e-8 or pair["residual_pct_injected"].nunique() < 3 or pair[pred_col].nunique() < 3:
            results[pred_name] = {
                "available": False,
                "n_obs": n_obs,
                "max_lag_tested": 0,
                "selected_lag": pd.NA,
                "p_value": np.nan,
                "significant": False,
                "score": np.nan,
                "reason": "constant_or_low_variance_series",
            }
            continue

        try:
            with contextlib.redirect_stdout(io.StringIO()):
                gc_out = grangercausalitytests(
                    np.column_stack([y_vals, x_vals]),
                    maxlag=max_feasible_lag,
                )
            pvals_by_lag = {
                lag: float(gc_out[lag][0]["ssr_ftest"][1])
                for lag in range(1, max_feasible_lag + 1)
            }
            best_lag = min(pvals_by_lag, key=lambda k: (pvals_by_lag[k], k))
            best_p = pvals_by_lag[best_lag]
            if np.isnan(best_p) or not np.isfinite(best_p):
                raise ValueError("non_finite_granger_pvalue")

            is_sig = bool(best_p < cfg.granger_alpha)
            pred_score = (
                _clamp01(1.0 - (best_p / cfg.granger_alpha) * 0.30)
                if is_sig
                else 0.0
            )
            results[pred_name] = {
                "available": True,
                "n_obs": n_obs,
                "max_lag_tested": max_feasible_lag,
                "selected_lag": int(best_lag),
                "p_value": best_p,
                "significant": is_sig,
                "score": pred_score,
                "reason": "tested_significant" if is_sig else "tested_not_significant",
            }
        except Exception as exc:
            results[pred_name] = {
                "available": False,
                "n_obs": n_obs,
                "max_lag_tested": max_feasible_lag,
                "selected_lag": pd.NA,
                "p_value": np.nan,
                "significant": False,
                "score": np.nan,
                "reason": f"test_unsuitable ({type(exc).__name__})",
            }

    return results


def compute_cause_granger_evidence(
    cause: str, granger_by_pred: dict[str, dict[str, object]]
) -> tuple[float, bool, str]:
    """Map predictor-level Granger results to a specific cause using explicit physical weights."""
    mapping = CAUSE_TO_GRANGER_WEIGHTS[cause]
    avail_weight = 0.0
    weighted_score = 0.0
    parts: list[str] = []

    for pred_name, w in mapping.items():
        res = granger_by_pred[pred_name]
        if res["available"]:
            avail_weight += w
            weighted_score += w * float(res["score"])
            parts.append(
                f"{pred_name}:p={res['p_value']:.4f}@L{res['selected_lag']}(s={res['score']:.2f})"
            )
        else:
            parts.append(f"{pred_name}:UNAVAIL({res['reason']})")

    if avail_weight <= 0.0:
        return np.nan, False, "; ".join(parts)
    return _clamp01(weighted_score / avail_weight), True, "; ".join(parts)


def rank_event_causes(
    fp_row: pd.Series,
    granger_by_pred: dict[str, dict[str, object]],
    cfg: RootCauseConfig,
) -> list[dict[str, object]]:
    """Compute signature, Granger, and final scores for all 7 causes on one event."""
    rule_evals = evaluate_signature_rules(fp_row)
    rows: list[dict[str, object]] = []

    for cause in CAUSES:
        evals = rule_evals[cause]
        app_evals = [e for e in evals if e.applicable]
        total_w = float(sum(e.weight for e in app_evals))
        sat_w = float(sum(e.weight * e.satisfaction for e in app_evals))
        sig_score = _clamp01(sat_w / total_w) if total_w > 0.0 else 0.0

        g_score, g_avail, g_detail = compute_cause_granger_evidence(cause, granger_by_pred)
        if g_avail:
            sig_w = cfg.signature_weight
            g_w = cfg.granger_weight
            final_score = _clamp01(sig_w * sig_score + g_w * g_score)
        else:
            # Explicit neutral renormalization when Granger evidence is unavailable
            sig_w = 1.0
            g_w = 0.0
            final_score = sig_score

        rule_trace = {
            e.rule_id: {
                "weight": e.weight,
                "applicable": e.applicable,
                "satisfaction": round(e.satisfaction, 6),
                "detail": e.detail,
            }
            for e in evals
        }
        sat_ids = [f"{e.rule_id}({e.satisfaction:.2f})" for e in app_evals if e.satisfaction > 0.0]
        supporting_text = (
            f"sig={sig_score:.3f} [{', '.join(sat_ids) if sat_ids else 'none'}] | "
            f"granger={'NA' if not g_avail else f'{g_score:.3f}'} ({g_detail})"
        )

        rows.append(
            {
                "event_id": str(fp_row["event_id"]),
                "inverter_id": str(fp_row["inverter_id"]),
                "start_time": pd.Timestamp(fp_row["start_time"]),
                "end_time": pd.Timestamp(fp_row["end_time"]),
                "duration_minutes": float(fp_row["duration_minutes"]),
                "event_shape": str(fp_row["event_shape"]),
                "time_of_day": str(fp_row["time_of_day"]),
                "cause": cause,
                "signature_score": sig_score,
                "applicable_rule_weight": total_w,
                "satisfied_rule_weight": sat_w,
                "n_rules_applicable": int(len(app_evals)),
                "n_rules_satisfied": int(sum(1 for e in app_evals if e.satisfaction >= 0.5)),
                "granger_evidence": g_score if g_avail else np.nan,
                "granger_available": g_avail,
                "signature_weight_used": sig_w,
                "granger_weight_used": g_w,
                "final_score": final_score,
                "granger_module_temp_avail": granger_by_pred["module_temp"]["available"],
                "granger_module_temp_p": granger_by_pred["module_temp"]["p_value"],
                "granger_module_temp_lag": granger_by_pred["module_temp"]["selected_lag"],
                "granger_module_temp_n": granger_by_pred["module_temp"]["n_obs"],
                "granger_module_temp_reason": granger_by_pred["module_temp"]["reason"],
                "granger_irradiance_avail": granger_by_pred["irradiance"]["available"],
                "granger_irradiance_p": granger_by_pred["irradiance"]["p_value"],
                "granger_irradiance_lag": granger_by_pred["irradiance"]["selected_lag"],
                "granger_irradiance_n": granger_by_pred["irradiance"]["n_obs"],
                "granger_irradiance_reason": granger_by_pred["irradiance"]["reason"],
                "granger_ac_dc_ratio_avail": granger_by_pred["ac_dc_ratio"]["available"],
                "granger_ac_dc_ratio_p": granger_by_pred["ac_dc_ratio"]["p_value"],
                "granger_ac_dc_ratio_lag": granger_by_pred["ac_dc_ratio"]["selected_lag"],
                "granger_ac_dc_ratio_n": granger_by_pred["ac_dc_ratio"]["n_obs"],
                "granger_ac_dc_ratio_reason": granger_by_pred["ac_dc_ratio"]["reason"],
                "supporting_physical_evidence": supporting_text,
                "rule_trace_json": json.dumps(rule_trace, sort_keys=True),
            }
        )

    rows.sort(key=lambda d: (-d["final_score"], -d["signature_score"], d["cause"]))
    top1, top2, top3 = rows[0], rows[1], rows[2]
    margin = float(top1["final_score"] - top2["final_score"])

    for idx, d in enumerate(rows, start=1):
        d["rank"] = idx
        d["top1_cause"] = top1["cause"]
        d["top1_final_score"] = top1["final_score"]
        d["top2_cause"] = top2["cause"]
        d["top2_final_score"] = top2["final_score"]
        d["top3_cause"] = top3["cause"]
        d["top3_final_score"] = top3["final_score"]
        d["top1_to_top2_margin"] = margin

    return rows


def build_rootcause_summary(
    ranked_df: pd.DataFrame,
    graph: nx.DiGraph,
    cfg: RootCauseConfig,
) -> str:
    """Build concise summary of knowledge graph, rankings, and Granger test availability."""
    top1_df = ranked_df[ranked_df["rank"] == 1].copy()
    top1_counts = top1_df["cause"].value_counts().to_dict()

    granger_summary_lines: list[str] = []
    for pred_name in GRANGER_PREDICTORS:
        avail_s = top1_df[f"granger_{pred_name}_avail"].astype(bool)
        p_s = top1_df.loc[avail_s, f"granger_{pred_name}_p"].dropna()
        n_sig = int((p_s < cfg.granger_alpha).sum())
        granger_summary_lines.append(
            f"  {pred_name:<14} available={int(avail_s.sum()):>2d}/32, "
            f"significant(p<{cfg.granger_alpha})={n_sig:>2d}, "
            f"unavailable={int((~avail_s).sum()):>2d}"
        )

    node_types = pd.Series(nx.get_node_attributes(graph, "node_type")).value_counts().to_dict()
    edge_types = pd.Series(nx.get_edge_attributes(graph, "edge_type")).value_counts().to_dict()

    cause_stats_lines: list[str] = []
    for cause in CAUSES:
        sub = ranked_df[ranked_df["cause"] == cause]
        g_av = int(sub["granger_available"].sum())
        cause_stats_lines.append(
            f"  {cause:<26} top1={int((sub['rank'] == 1).sum()):>2d} | "
            f"sig_mean={sub['signature_score'].mean():.3f} | "
            f"final_mean={sub['final_score'].mean():.3f} | "
            f"granger_avail={g_av:>2d}/32"
        )

    lines = [
        "=" * 92,
        "PV-RCA PHASE 2 STEP 4 - KNOWLEDGE GRAPH & ROOT-CAUSE RANKING SUMMARY",
        "=" * 92,
        f"Fingerprints input:   {cfg.fingerprints_path}",
        f"Flags input:          {cfg.injected_flags_path} (label-free)",
        f"Knowledge graph out:  {cfg.out_graph_path}",
        f"Ranked causes out:    {cfg.out_ranked_path}",
        "",
        "1. KNOWLEDGE GRAPH STRUCTURE",
        f"  Nodes ({graph.number_of_nodes()}): {node_types}",
        f"  Edges ({graph.number_of_edges()}): {edge_types}",
        "",
        "2. RANKING OVERVIEW (32 EVENTS x 7 CAUSES = 224 ROWS)",
        f"  Top-1 cause distribution: {top1_counts}",
        f"  Top-1 final score range:  min={top1_df['final_score'].min():.4f}, "
        f"median={top1_df['final_score'].median():.4f}, max={top1_df['final_score'].max():.4f}",
        f"  Top-1 to Top-2 margin:    min={top1_df['top1_to_top2_margin'].min():.4f}, "
        f"median={top1_df['top1_to_top2_margin'].median():.4f}, max={top1_df['top1_to_top2_margin'].max():.4f}",
        "",
        "3. PER-CAUSE SUMMARY",
        *cause_stats_lines,
        "",
        "4. GRANGER CAUSALITY AVAILABILITY ([start_time - 1h, end_time], maxlag<=4, alpha=0.05)",
        *granger_summary_lines,
        "  Unavailable handling: When all mapped predictors for a cause are unavailable",
        "    (e.g., n < 8 observations or constant/missing AC/DC series), granger_evidence is",
        "    preserved as NA and final_score renormalizes cleanly to 1.0 * signature_score",
        "    so missing tests are never penalized as negative 0.0 evidence.",
        "",
        "5. DOCUMENTED NOTE ON PROJECT PLAN REFERENCE",
        "  - report/PV-RCA_3-Day_Project_Plan.pdf was not present in the workspace on disk;",
        "    cause-to-signal relationships follow standard solar PV physics and the fault",
        "    mechanisms documented in README.md and report/injection_summary.txt without",
        "    referencing any injection labels.",
        "=" * 92,
    ]
    return "\n".join(lines) + "\n"


def run_validation(
    fp_df: pd.DataFrame,
    ranked_df: pd.DataFrame,
    flags_df: pd.DataFrame,
    graph: nx.DiGraph,
    pre_hashes: dict[Path, str],
    cfg: RootCauseConfig,
) -> tuple[list[tuple[str, bool, str, str]], str]:
    """Run all 13 mandatory checks + 5-event manual audit and format validation report."""
    checks: list[tuple[str, bool, str, str]] = []

    # 1. All 32 fingerprints processed
    n_ev = int(ranked_df["event_id"].nunique())
    c1 = (n_ev == 32) and (set(ranked_df["event_id"]) == set(fp_df["event_id"]))
    checks.append(("1. All 32 fingerprints processed", c1, "32 unique events matching fingerprints.csv", f"n_events={n_ev}"))

    # 2. Every event has 7 candidate causes
    per_ev_counts = ranked_df.groupby("event_id")["cause"].nunique()
    c2 = bool(len(ranked_df) == 224 and (per_ev_counts == 7).all())
    checks.append(("2. Every event has seven candidate causes", c2, "224 rows (7 per event)", f"rows={len(ranked_df)}, min_per_ev={int(per_ev_counts.min())}, max_per_ev={int(per_ev_counts.max())}"))

    # 3. No duplicate event-cause combinations
    n_dups = int(ranked_df.duplicated(subset=["event_id", "cause"]).sum())
    c3 = n_dups == 0
    checks.append(("3. No duplicate event-cause combinations", c3, "0 duplicates", f"duplicates={n_dups}"))

    # 4. All scores finite and within [0, 1]
    sig_ok = bool(np.isfinite(ranked_df["signature_score"]).all() and ((ranked_df["signature_score"] >= 0.0) & (ranked_df["signature_score"] <= 1.0)).all())
    fin_ok = bool(np.isfinite(ranked_df["final_score"]).all() and ((ranked_df["final_score"] >= 0.0) & (ranked_df["final_score"] <= 1.0)).all())
    g_non_na = ranked_df["granger_evidence"].dropna()
    g_ok = bool(np.isfinite(g_non_na).all() and ((g_non_na >= 0.0) & (g_non_na <= 1.0)).all())
    c4 = sig_ok and fin_ok and g_ok
    checks.append(("4. All scores finite and within [0, 1]", c4, "signature, available granger, final in [0,1]", f"sig_ok={sig_ok}, fin_ok={fin_ok}, g_ok={g_ok} (g_na={int(ranked_df['granger_evidence'].isna().sum())})"))

    # 5. Ranking sorted correctly
    c5 = True
    for _, grp in ranked_df.groupby("event_id", sort=False):
        if grp["rank"].tolist() != [1, 2, 3, 4, 5, 6, 7]:
            c5 = False
        scores = grp["final_score"].to_numpy()
        if np.any(np.diff(scores) > 1e-12):
            c5 = False
    checks.append(("5. Ranking sorted correctly", c5, "rank 1..7 & non-increasing final_score", f"sorted_ok={c5}"))

    # 6. Top-three candidates distinct
    c6 = True
    for _, grp in ranked_df.groupby("event_id", sort=False):
        r0 = grp.iloc[0]
        if len({r0["top1_cause"], r0["top2_cause"], r0["top3_cause"]}) != 3:
            c6 = False
    checks.append(("6. Top-three candidates distinct", c6, "3 distinct causes per event", f"distinct_ok={c6}"))

    # 7. Knowledge graph contains all expected nodes and relationships
    expected_nodes = {
        "Irradiance",
        "Module_Temperature",
        "DC_Power",
        "AC_Power",
        "Performance_Ratio",
        "Inverter",
        *CAUSES,
    }
    graph_loaded = nx.read_graphml(cfg.out_graph_path)
    has_all_nodes = expected_nodes.issubset(set(graph_loaded.nodes()))
    has_phys_edges = graph_loaded.has_edge("Irradiance", "DC_Power") and graph_loaded.has_edge("Inverter", "AC_Power")
    causes_with_edges = all(graph_loaded.out_degree(c) >= 3 for c in CAUSES)
    causes_have_actions = all(bool(graph_loaded.nodes[c].get("recommended_action", "")) for c in CAUSES)
    c7 = bool(has_all_nodes and has_phys_edges and causes_with_edges and causes_have_actions)
    checks.append(("7. Knowledge graph contains expected nodes & edges", c7, "13 expected nodes, physical & cause-effect edges, recommended_action", f"nodes={graph_loaded.number_of_nodes()}, edges={graph_loaded.number_of_edges()}, all_nodes={has_all_nodes}, causes_connected={causes_with_edges}, actions={causes_have_actions}"))

    # 8. Granger tests use correct time windows [start_time - 1h, end_time]
    c8 = True
    for _, fp_r in fp_df.iterrows():
        w_start = pd.Timestamp(fp_r["start_time"]) - pd.Timedelta(minutes=cfg.granger_pre_window_minutes)
        w_end = pd.Timestamp(fp_r["end_time"])
        expected_n = int(
            (
                (flags_df["inverter_id"] == fp_r["inverter_id"])
                & (flags_df["timestamp"] >= w_start)
                & (flags_df["timestamp"] <= w_end)
                & (flags_df["is_valid_physics_injected"].astype(bool))
            ).sum()
        )
        ev_r = ranked_df[ranked_df["event_id"] == fp_r["event_id"]].iloc[0]
        if int(ev_r["granger_module_temp_n"]) != expected_n or int(ev_r["granger_irradiance_n"]) != expected_n:
            c8 = False
    checks.append(("8. Granger tests use correct [start-1h, end] windows", c8, "exact observation counts in [start-1h, end]", f"window_counts_match={c8}"))

    # 9. Insufficient observations handled safely
    short_evs = fp_df[fp_df["n_observations"] <= 3]["event_id"].tolist()
    short_rows = ranked_df[ranked_df["event_id"].isin(short_evs)]
    short_safe = bool(
        (~short_rows["granger_available"]).all()
        and short_rows["granger_evidence"].isna().all()
        and np.allclose(short_rows["final_score"], short_rows["signature_score"])
    )
    c9 = short_safe
    checks.append(("9. Insufficient observations handled safely", c9, "short windows mark granger NA & renormalize weight=1.0", f"short_events={len(short_evs)}, safe={short_safe}"))

    # 10. Every score traceable to individual rules
    c10 = True
    max_trace_err = 0.0
    for _, row in ranked_df.iterrows():
        trace = json.loads(row["rule_trace_json"])
        app_w = sum(v["weight"] for v in trace.values() if v["applicable"])
        sat_w = sum(v["weight"] * v["satisfaction"] for v in trace.values() if v["applicable"])
        recomputed_sig = _clamp01(sat_w / app_w) if app_w > 0.0 else 0.0
        err = abs(recomputed_sig - float(row["signature_score"]))
        max_trace_err = max(max_trace_err, err)
        if err > 1e-5:
            c10 = False
    checks.append(("10. Every score traceable to individual rules", c10, "recomputed signature == CSV within 1e-5", f"max_trace_err={max_trace_err:.2e}"))

    # 11. No injection labels or fault IDs accessed
    script_text = Path(__file__).read_text(encoding="utf-8")
    read_csv_lines = [ln.strip() for ln in script_text.splitlines() if "read_csv(" in ln]
    reads_labels = any("label" in ln.lower() or "injected_test_data" in ln.lower() for ln in read_csv_lines)
    no_label_cols = len(FORBIDDEN_LABEL_COLUMNS.intersection(ranked_df.columns)) == 0
    c11 = (not reads_labels) and no_label_cols
    checks.append(("11. No injection labels or fault IDs accessed", c11, "0 label reads, 0 label cols in outputs", f"reads_labels={reads_labels}, no_label_cols={no_label_cols}"))

    # 12. Determinism check (recompute one pass in memory and verify exact parity)
    recomputed_rows: list[dict[str, object]] = []
    for _, fp_r in fp_df.iterrows():
        g_res = run_event_granger_tests(fp_r, flags_df, cfg)
        recomputed_rows.extend(rank_event_causes(fp_r, g_res, cfg))
    recomputed_df = pd.DataFrame(recomputed_rows)
    c12 = bool(
        (recomputed_df["event_id"].values == ranked_df["event_id"].values).all()
        and (recomputed_df["cause"].values == ranked_df["cause"].values).all()
        and np.allclose(recomputed_df["final_score"], ranked_df["final_score"], equal_nan=True)
        and np.allclose(recomputed_df["signature_score"], ranked_df["signature_score"], equal_nan=True)
    )
    checks.append(("12. Results deterministic across two executions", c12, "exact parity on re-execution", f"deterministic={c12}"))

    # 13. All previous outputs remain unchanged
    post_hashes = {p: sha256_file(p) for p in pre_hashes}
    c13 = all(pre_hashes[p] == post_hashes[p] for p in pre_hashes)
    checks.append(("13. All previous outputs remain unchanged", c13, f"all {len(pre_hashes)} SHA-256 hashes unchanged", f"verified={len(pre_hashes)}, matched={c13}"))

    # Manual audit of 6 physically diverse events (selected strictly by physical fingerprint traits)
    audit_ids = ["EVT_0013", "EVT_0027", "EVT_0016", "EVT_0009", "EVT_0022", "EVT_0030"]
    audit_lines: list[str] = []
    for eid in audit_ids:
        fp_r = fp_df[fp_df["event_id"] == eid].iloc[0]
        ev_ranks = ranked_df[ranked_df["event_id"] == eid].sort_values("rank")
        audit_lines.append("")
        audit_lines.append(
            f"--- Audit {eid} | inv={fp_r['inverter_id']} | {fp_r['start_time']} -> {fp_r['end_time']} "
            f"({fp_r['duration_minutes']:.0f}m, shape={fp_r['event_shape']}, tod={fp_r['time_of_day']}) ---"
        )
        audit_lines.append(
            f"  Physical summary: dc_pct={fp_r['dc_power_pct_dev']:+.1f}%({fp_r['dc_power_direction']}), "
            f"ac_pct={fp_r['ac_power_pct_dev']:+.1f}%({fp_r['ac_power_direction']}), "
            f"pr_pct={fp_r['performance_ratio_pct_dev']:+.1f}%({fp_r['performance_ratio_direction']}), "
            f"acdc={fp_r['ac_dc_ratio_direction']}, irr={fp_r['irradiance_direction']}, "
            f"temp={fp_r['module_temp_direction']}, res_mean={fp_r['irr_power_consistency_mean']:+.2f}%"
        )
        for _, rr in ev_ranks.head(4).iterrows():
            g_str = "NA" if pd.isna(rr["granger_evidence"]) else f"{rr['granger_evidence']:.4f}"
            audit_lines.append(
                f"  #{int(rr['rank'])} {rr['cause']:<26} final={rr['final_score']:.4f} "
                f"(sig={rr['signature_score']:.4f}, granger={g_str}) | {rr['supporting_physical_evidence']}"
            )

    lines = [
        "=" * 94,
        "PV-RCA PHASE 2 STEP 4 - KNOWLEDGE GRAPH & ROOT-CAUSE VALIDATION REPORT",
        "=" * 94,
        f"Ranked causes CSV:    {cfg.out_ranked_path}",
        f"Knowledge graph GML:  {cfg.out_graph_path}",
        "",
        "1. MANDATORY VERIFICATION CHECKS",
    ]
    for name, ok, exp, act in checks:
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        lines.append(f"         Expected: {exp}")
        lines.append(f"         Actual:   {act}")

    lines.extend(["", "2. MANUAL EVENT AUDITS (6 PHYSICALLY DIVERSE EVENTS)", *audit_lines, "=" * 94])
    return checks, "\n".join(lines) + "\n"


def run_rootcause_pipeline(cfg: RootCauseConfig | None = None) -> tuple[pd.DataFrame, nx.DiGraph]:
    """Execute Phase 2 Step 4 knowledge graph construction, scoring, Granger tests, and validation."""
    config = cfg or RootCauseConfig()

    immutable_paths = [
        config.fingerprints_path,
        config.injected_flags_path,
        config.clean_features_path,
        config.clean_flags_path,
        config.clean_events_path,
        config.injected_data_path,
        config.labels_path,
        config.injected_events_path,
        config.fingerprint_summary_path,
        config.fingerprint_validation_path,
    ]
    for p in immutable_paths:
        if not p.exists():
            raise FileNotFoundError(f"Required prior file missing: {p}")
    pre_hashes = {p: sha256_file(p) for p in immutable_paths}

    fp_df = pd.read_csv(
        config.fingerprints_path,
        parse_dates=["start_time", "end_time", "event_midpoint_time"],
    )
    assert_no_label_columns(fp_df, config.fingerprints_path.name)

    flags_df = pd.read_csv(config.injected_flags_path, parse_dates=["timestamp"])
    assert_no_label_columns(flags_df, config.injected_flags_path.name)
    flags_df["ac_dc_ratio_injected"] = np.where(
        flags_df["dc_power_injected"] > 0.0,
        flags_df["ac_power_injected"] / flags_df["dc_power_injected"],
        np.nan,
    )
    flags_df = flags_df.sort_values(["timestamp", "inverter_id"]).reset_index(drop=True)

    graph = build_knowledge_graph()
    config.out_graph_path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, config.out_graph_path)

    ranked_rows: list[dict[str, object]] = []
    for _, fp_row in fp_df.sort_values("event_id").iterrows():
        granger_res = run_event_granger_tests(fp_row, flags_df, config)
        ranked_rows.extend(rank_event_causes(fp_row, granger_res, config))

    ranked_df = pd.DataFrame(ranked_rows)
    ranked_df.to_csv(config.out_ranked_path, index=False)

    summary_text = build_rootcause_summary(ranked_df, graph, config)
    config.out_summary_path.write_text(summary_text, encoding="utf-8")

    checks, val_text = run_validation(
        fp_df=fp_df,
        ranked_df=ranked_df,
        flags_df=flags_df,
        graph=graph,
        pre_hashes=pre_hashes,
        cfg=config,
    )
    config.out_validation_path.write_text(val_text, encoding="utf-8")

    print(summary_text)
    print(val_text)

    failed = [name for name, ok, _, _ in checks if not ok]
    if failed:
        raise RuntimeError(f"Root-cause validation failed for: {failed}")
    return ranked_df, graph


if __name__ == "__main__":
    try:
        run_rootcause_pipeline()
    except Exception as exc:
        print(f"[ERROR] Root-cause ranking failed: {exc}", file=sys.stderr)
        sys.exit(1)
