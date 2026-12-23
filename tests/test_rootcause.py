"""Automated tests for PV-RCA Root-Cause Analysis, Knowledge Graph & Label Isolation."""

from __future__ import annotations

from pathlib import Path
import networkx as nx
import pandas as pd


EXPECTED_CAUSES = {
    "Soiling",
    "Partial_Shading",
    "Inverter_Fault",
    "String_Module_Degradation",
    "Sensor_Fault",
    "Grid_Curtailment",
    "Environmental_Transient",
}


def test_seven_causes_and_rankings(ranked_causes_df: pd.DataFrame) -> None:
    assert len(ranked_causes_df) == 32 * 7
    assert ranked_causes_df["event_id"].nunique() == 32
    assert set(ranked_causes_df["cause"].unique()) == EXPECTED_CAUSES
    assert int(ranked_causes_df.duplicated(subset=["event_id", "cause"]).sum()) == 0
    assert ranked_causes_df["signature_score"].between(0.0, 1.0).all()
    assert ranked_causes_df["final_score"].between(0.0, 1.0).all()


def test_missing_granger_renormalization(ranked_causes_df: pd.DataFrame) -> None:
    no_g = ranked_causes_df[~ranked_causes_df["granger_available"].astype(bool)]
    assert len(no_g) > 0
    assert no_g["granger_evidence"].isna().all()
    assert (no_g["final_score"] - no_g["signature_score"]).abs().max() < 1e-12


def test_knowledge_graph_and_actions(project_root: Path, diagnoses_payload: dict) -> None:
    g = nx.read_graphml(project_root / "results" / "knowledge_graph.graphml")
    assert g.number_of_nodes() == 13
    assert g.number_of_edges() == 33
    for d in diagnoses_payload["diagnoses"]:
        assert isinstance(d["recommended_action"], str) and len(d["recommended_action"]) > 0


def test_no_label_leakage_in_diagnosis_scripts(project_root: Path) -> None:
    src_dir = project_root / "src"
    for name in ("03_detect.py", "04_fingerprint.py", "05_rootcause.py", "06_confidence.py"):
        lines = (src_dir / name).read_text(encoding="utf-8").splitlines()
        leaks = [
            ln for ln in lines
            if ("label" in ln.lower() or "injected_test_data" in ln.lower()) and "read_csv(" in ln
        ]
        assert leaks == [], f"Unexpected label/raw-injected read_csv in {name}: {leaks}"
    fp_cols = set(pd.read_csv(project_root / "results" / "fingerprints.csv", nrows=1).columns)
    assert fp_cols.isdisjoint({"injected_fault_type", "injected_injection_id", "is_injected"})
