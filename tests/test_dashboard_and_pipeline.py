"""Automated tests for Streamlit dashboard (app.py) & Pipeline orchestrator (run_all.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from streamlit.testing.v1 import AppTest
from conftest import sha256_file


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_dashboard_all_pages_and_immutability(project_root: Path) -> None:
    protected = [
        *sorted((project_root / "data" / "clean").glob("*.csv")),
        *sorted((project_root / "data" / "injected").glob("*.csv")),
        *sorted((project_root / "results").glob("*.csv")),
        project_root / "results" / "diagnoses.json",
        project_root / "results" / "knowledge_graph.graphml",
        *sorted((project_root / "results" / "figures").glob("*.png")),
    ]
    pre_hashes = {p: sha256_file(p) for p in protected}

    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception

    pages = list(at.sidebar.radio[0].options)
    assert len(pages) == 7
    for page in pages:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"Exception on {page}: {at.exception}"
        assert not at.error, f"Error alert on {page}: {at.error}"

    # Verify event selection across diverse event types
    for eid in ("EVT_0001", "EVT_0009", "EVT_0012", "EVT_0024"):
        at.sidebar.selectbox[0].set_value(eid).run()
        for pg in ("Page 4 – Root-Cause Diagnosis", "Page 5 – Confidence & Counterfactual Analysis"):
            at.sidebar.radio[0].set_value(pg).run()
            assert not at.exception and not at.error

    # Verify Page 3 detector switcher across all 5 detectors
    at.sidebar.radio[0].set_value("Page 3 – Anomaly Detection").run()
    for d_opt in at.selectbox[0].options:
        at.selectbox[0].set_value(d_opt).run()
        assert not at.exception and not at.error

    # Verify graceful missing-file exception handling & read-only detector event grouping
    app_mod = _load_mod("pv_rca_app_test", project_root / "app.py")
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
    assert run_all.main(["--list-stages"]) == 0

    fail_s = tmp_path / "fail_s1.py"
    marker = tmp_path / "stage2_ran.txt"
    skip_s = tmp_path / "skip_s2.py"
    fail_s.write_text("import sys; sys.exit(3)\n", encoding="utf-8")
    skip_s.write_text(f"from pathlib import Path; Path(r'{marker}').write_text('YES')\n", encoding="utf-8")

    bad_stages = (
        run_all.PipelineStage(1, "Failing Stage", str(fail_s), ()),
        run_all.PipelineStage(2, "Subsequent Stage", str(skip_s), ()),
    )
    halted = False
    try:
        run_all.run_pipeline(stages=bad_stages, project_root=tmp_path)
    except RuntimeError:
        halted = True

    assert halted
    assert not marker.exists()
