"""Automated tests for diagnosis-first Streamlit dashboard (app.py) & Pipeline (run_all.py)."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import sys
import pandas as pd
from streamlit.testing.v1 import AppTest
from conftest import sha256_file


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_dashboard_diagnosis_first_and_immutability(project_root: Path) -> None:
    protected = [
        *sorted((project_root / "data" / "clean").glob("*.csv")),
        *sorted((project_root / "data" / "injected").glob("*.csv")),
        *sorted((project_root / "results").glob("*.csv")),
        project_root / "results" / "diagnoses.json",
        project_root / "results" / "knowledge_graph.graphml",
        *sorted((project_root / "results" / "figures").glob("*.png")),
    ]
    pre_hashes = {p: sha256_file(p) for p in protected}

    # Ensure diagnosis dashboard never reads test_set_labels.csv anywhere in code/loaders
    app_lines = (project_root / "app.py").read_text(encoding="utf-8").splitlines()
    loader_lines = [ln for ln in app_lines if ("load_" in ln or "read_csv" in ln or "open(" in ln) and "test_set_labels" in ln]
    assert loader_lines == []

    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception and not at.error

    # Landing page must be Main Dashboard – Root-Cause Triage
    pages = list(at.sidebar.radio[0].options)
    assert pages[0] == "Main Dashboard – Root-Cause Triage"
    assert len(pages) == 6

    # Test clickable "View Diagnosis" button from landing page -> navigates to Event Diagnosis
    view_btns = [b for b in at.button if b.key == "hist_btn_EVT_0006"]
    assert len(view_btns) == 1
    view_btns[0].click().run()
    assert not at.exception and not at.error
    assert at.sidebar.radio[0].value == "Event Diagnosis – Root Cause & Action Plan"
    assert at.sidebar.selectbox[0].value == "EVT_0006"

    # Visit all 6 pages cleanly
    for page in pages:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"Exception on {page}: {at.exception}"
        assert not at.error, f"Error alert on {page}: {at.error}"

    # Verify all 5 required Section 9 validation events on Event Diagnosis page & exact source parity
    app_mod = _load_mod("pv_rca_app_test", project_root / "app.py")
    ev_master = app_mod.build_event_master_table().set_index("event_id")
    src_diagnoses = {
        d["event_id"]: d
        for d in json.loads((project_root / "results" / "diagnoses.json").read_text(encoding="utf-8"))["diagnoses"]
    }
    src_cf = pd.read_csv(project_root / "results" / "counterfactual_results.csv").set_index("event_id")
    src_fp = pd.read_csv(project_root / "results" / "fingerprints.csv").set_index("event_id")
    src_ranks = pd.read_csv(project_root / "results" / "ranked_causes.csv")

    required_validation_events = {
        "EVT_0006": ("Partial_Shading", "DIAGNOSED", "Circular Consistency-Only", "HIGH"),
        "EVT_0001": ("Grid_Curtailment", "DIAGNOSED", "Independent", "HIGH"),
        "EVT_0002": ("Partial_Shading", "NEEDS INVESTIGATION", "Circular Consistency-Only", "HIGH"),
        "EVT_0030": ("Inverter_Fault", "UNKNOWN", "Unavailable", "UNKNOWN / NEEDS INVESTIGATION"),
        "EVT_0014": ("Inverter_Fault", "UNKNOWN", "Independent (Unexplained DC Trip)", "UNKNOWN / NEEDS INVESTIGATION"),
    }

    for eid, (exp_cause, exp_pres, exp_cf_type, exp_sci) in required_validation_events.items():
        at.sidebar.selectbox[0].set_value(eid).run()
        at.sidebar.radio[0].set_value("Event Diagnosis – Root Cause & Action Plan").run()
        assert not at.exception and not at.error

        row = ev_master.loc[eid]
        src_d = src_diagnoses[eid]
        assert row["top1_cause"] == exp_cause == src_d["top1_cause"]
        assert row["diagnosis_status"] == exp_pres
        assert row["cf_evidence_type"] == exp_cf_type
        assert row["confidence_classification"] == exp_sci == src_d["final_status"]

        # Verify CSV & PDF export generators match source data strictly
        ev_ranks = src_ranks[src_ranks["event_id"] == eid].sort_values("rank")
        csv_bytes = app_mod.generate_event_csv_bytes(
            src_d, row, ev_ranks, src_fp.loc[eid], src_cf.loc[eid]
        )
        pdf_bytes = app_mod.generate_event_pdf_bytes(
            src_d, row, ev_ranks, src_fp.loc[eid], src_cf.loc[eid], app_mod.MAINTENANCE_DETAILS["UNKNOWN"]
        )
        exported_df = pd.read_csv(io.BytesIO(csv_bytes))
        assert exported_df.iloc[0]["event_id"] == eid
        assert exported_df.iloc[0]["most_likely_root_cause"] == src_d["top1_cause"]
        assert pdf_bytes[:4] == b"%PDF" and len(pdf_bytes) > 1500

    # Verify Anomaly Detection detector switcher across all 5 detectors
    at.sidebar.radio[0].set_value("Anomaly Detection – Detectors & Consensus").run()
    for d_opt in at.selectbox[0].options:
        at.selectbox[0].set_value(d_opt).run()
        assert not at.exception and not at.error

    # Verify graceful missing-file handling & read-only detector grouping
    phys_evs = app_mod.load_detector_events_cached(
        "physics_flag",
        str(project_root / "data" / "injected" / "injected_detector_flags.csv"),
        str(project_root / "data" / "injected" / "injected_events.csv"),
    )
    assert len(phys_evs) == 51
    try:
        app_mod._require_file(project_root / "results" / "DOES_NOT_EXIST.csv")
        assert False, "Expected FileNotFoundError"
    except FileNotFoundError:
        pass

    for p, digest in pre_hashes.items():
        assert sha256_file(p) == digest, f"Dashboard altered protected output {p}"


def test_run_all_order_and_fail_fast(project_root: Path, tmp_path: Path) -> None:
    run_all = _load_mod("pv_rca_run_all_test", project_root / "run_all.py")
    rels = [s.script_rel for s in run_all.PIPELINE_STAGES]
    assert rels == [
        "src/01_preprocess.py",
        "src/02_features.py",
        "src/03_detect.py",
        "src/07_inject.py",
        "src/detect_injected.py",
        "src/04_fingerprint.py",
        "src/05_rootcause.py",
        "src/06_confidence.py",
        "src/08_evaluate.py",
        "src/09_ablation.py",
        "src/10_calibration.py",
        "src/11_visualize.py",
    ]
    bad_stage = run_all.PipelineStage(99, "Failing stage", "src/does_not_exist.py", ())
    try:
        run_all.run_stage(bad_stage, 1, tmp_path)
        assert False, "Expected FileNotFoundError on missing stage script"
    except FileNotFoundError:
        pass
