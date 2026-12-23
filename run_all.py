"""PV-RCA Final End-to-End Pipeline Orchestrator.

Executes every implemented Phase 1, Phase 2, and Phase 3 stage strictly in
dependency order via subprocess calls, halting immediately if any stage fails or
its expected outputs are missing.

Actual verified execution order:
  1.  src/01_preprocess.py     (Raw Plant 1 CSVs -> clean merged & aggregated)
  2.  src/02_features.py       (Clean merged -> chronological split & physics features)
  3.  src/03_detect.py         (Clean features -> baseline detector flags & 57 events)
  4.  src/07_inject.py         (Clean features + events -> 70 controlled test injections)
  5.  src/detect_injected.py   (Frozen clean models -> injected flags & 32 test events)
  6.  src/04_fingerprint.py    (32 test events -> physical fingerprints)
  7.  src/05_rootcause.py      (Fingerprints + NetworkX + Granger -> ranked causes)
  8.  src/06_confidence.py     (Counterfactuals + 20 stability runs + Q90 -> diagnoses.json)
  9.  src/08_evaluate.py       (1-to-1 >=50% overlap detection, attribution & CF metrics)
  10. src/09_ablation.py       (Detector & attribution ablation + 1k-trial random baseline)
  11. src/10_calibration.py    (Original vs circular-aware calibration & UNKNOWN analysis)
  12. src/11_visualize.py      (4 publication figures & figure validation report)

Note: Does NOT modify upstream stage algorithms and does NOT auto-launch the
Streamlit dashboard (launch separately with `streamlit run app.py`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class PipelineStage:
    """Definition of a single sequential PV-RCA pipeline stage."""

    stage_id: int
    name: str
    script_rel: str
    expected_outputs: tuple[str, ...]


PIPELINE_STAGES: tuple[PipelineStage, ...] = (
    PipelineStage(
        stage_id=1,
        name="Data Preprocessing",
        script_rel="src/01_preprocess.py",
        expected_outputs=(
            "data/clean/plant1_merged.csv",
            "data/clean/plant1_aggregated.csv",
            "report/preprocessing_summary.txt",
        ),
    ),
    PipelineStage(
        stage_id=2,
        name="Physics Feature Engineering",
        script_rel="src/02_features.py",
        expected_outputs=(
            "data/clean/features.csv",
            "report/feature_summary.txt",
        ),
    ),
    PipelineStage(
        stage_id=3,
        name="Clean-Data Anomaly Detection",
        script_rel="src/03_detect.py",
        expected_outputs=(
            "data/clean/detector_flags.csv",
            "data/clean/events.csv",
            "report/detection_summary.txt",
        ),
    ),
    PipelineStage(
        stage_id=4,
        name="Controlled Test Fault Injection",
        script_rel="src/07_inject.py",
        expected_outputs=(
            "data/injected/injected_test_data.csv",
            "data/injected/test_set_labels.csv",
            "report/injection_summary.txt",
        ),
    ),
    PipelineStage(
        stage_id=5,
        name="Injected-Data Anomaly Detection",
        script_rel="src/detect_injected.py",
        expected_outputs=(
            "data/injected/injected_detector_flags.csv",
            "data/injected/injected_events.csv",
            "results/injected_detection_summary.txt",
            "results/phase2_step2_validation.txt",
        ),
    ),
    PipelineStage(
        stage_id=6,
        name="Event Fingerprinting",
        script_rel="src/04_fingerprint.py",
        expected_outputs=(
            "results/fingerprints.csv",
            "results/fingerprint_summary.txt",
            "results/fingerprint_validation.txt",
        ),
    ),
    PipelineStage(
        stage_id=7,
        name="Knowledge Graph & Root-Cause Ranking",
        script_rel="src/05_rootcause.py",
        expected_outputs=(
            "results/ranked_causes.csv",
            "results/knowledge_graph.graphml",
            "results/rootcause_summary.txt",
            "results/rootcause_validation.txt",
        ),
    ),
    PipelineStage(
        stage_id=8,
        name="Counterfactual Validation & Confidence Estimation",
        script_rel="src/06_confidence.py",
        expected_outputs=(
            "results/diagnoses.json",
            "results/counterfactual_results.csv",
            "results/stability_experiments.csv",
            "results/confidence_summary.txt",
            "results/phase2_final_validation.txt",
        ),
    ),
    PipelineStage(
        stage_id=9,
        name="Evaluation Framework",
        script_rel="src/08_evaluate.py",
        expected_outputs=(
            "results/detection_metrics.csv",
            "results/attribution_metrics.csv",
            "results/counterfactual_metrics.csv",
            "results/evaluation_summary.txt",
            "results/evaluation_validation.txt",
        ),
    ),
    PipelineStage(
        stage_id=10,
        name="Ablation Study",
        script_rel="src/09_ablation.py",
        expected_outputs=(
            "results/ablation_results.csv",
            "results/ablation_summary.txt",
            "results/ablation_validation.txt",
        ),
    ),
    PipelineStage(
        stage_id=11,
        name="Confidence Calibration Analysis",
        script_rel="src/10_calibration.py",
        expected_outputs=(
            "results/calibration_results.csv",
            "results/calibration_summary.txt",
            "results/calibration_validation.txt",
        ),
    ),
    PipelineStage(
        stage_id=12,
        name="Scientific Visualizations",
        script_rel="src/11_visualize.py",
        expected_outputs=(
            "results/figures/fig1_pv_power_environment.png",
            "results/figures/fig2_detection_comparison.png",
            "results/figures/fig3_rootcause_attribution.png",
            "results/figures/fig4_confidence_counterfactual.png",
            "results/figure_descriptions.txt",
            "results/figure_validation.txt",
        ),
    ),
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_stage(stage: PipelineStage, total_stages: int, project_root: Path) -> float:
    """Run a single pipeline script in a fresh subprocess and verify outputs."""
    script_path = project_root / stage.script_rel
    if not script_path.exists():
        raise FileNotFoundError(f"Missing required stage script: {script_path}")

    print(f"[{stage.stage_id:02d}/{total_stages:02d}] START {stage.name} ({stage.script_rel})", flush=True)
    t0 = time.perf_counter()

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUTF8"] = "1"

    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(project_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - t0

    if proc.returncode != 0:
        print(f"[{stage.stage_id:02d}/{total_stages:02d}] FAILED ({elapsed:.2f}s) exit={proc.returncode}", flush=True)
        if proc.stdout:
            print("--- STDOUT ---\n" + proc.stdout.strip(), flush=True)
        if proc.stderr:
            print("--- STDERR ---\n" + proc.stderr.strip(), flush=True)
        raise RuntimeError(f"Stage {stage.stage_id} ({stage.script_rel}) failed with exit code {proc.returncode}")

    missing_outputs = [rel for rel in stage.expected_outputs if not (project_root / rel).exists()]
    if missing_outputs:
        raise FileNotFoundError(
            f"Stage {stage.stage_id} ({stage.script_rel}) completed but missing expected outputs: {missing_outputs}"
        )

    print(
        f"[{stage.stage_id:02d}/{total_stages:02d}] DONE  {stage.name} ({elapsed:.2f}s) -> verified {len(stage.expected_outputs)} outputs",
        flush=True,
    )
    return elapsed


def run_pipeline(
    stages: tuple[PipelineStage, ...] = PIPELINE_STAGES,
    project_root: Path = PROJECT_ROOT,
    from_stage: int = 1,
) -> int:
    """Execute PV-RCA stages sequentially from `from_stage` and halt immediately on error."""
    selected = tuple(s for s in stages if s.stage_id >= from_stage)
    if not selected:
        raise ValueError(f"No pipeline stages matched --from-stage={from_stage}")

    # Safely ensure clean top-level output folders exist
    for rel_dir in ("data/clean", "data/injected", "results/figures", "report"):
        (project_root / rel_dir).mkdir(parents=True, exist_ok=True)

    print("=" * 88, flush=True)
    print("PV-RCA END-TO-END PIPELINE EXECUTION", flush=True)
    print(f"Project root: {project_root}", flush=True)
    print(f"Python exe:   {sys.executable}", flush=True)
    print(f"Stages run:   {len(selected)} (starting at stage {selected[0].stage_id})", flush=True)
    print("=" * 88, flush=True)

    total_t0 = time.perf_counter()
    for stage in selected:
        run_stage(stage, len(stages), project_root)

    total_elapsed = time.perf_counter() - total_t0
    print("=" * 88, flush=True)
    print(f"PIPELINE COMPLETED SUCCESSFULLY in {total_elapsed:.2f}s ({len(selected)}/{len(stages)} stages run)", flush=True)
    print("To inspect results interactively, run: streamlit run app.py", flush=True)
    print("=" * 88, flush=True)
    return 0


def run_clean_sandbox_test(source_root: Path = PROJECT_ROOT) -> int:
    """Execute the full 12-stage pipeline from a clean output state inside a temporary copy."""
    print("=" * 88, flush=True)
    print("PV-RCA ISOLATED CLEAN-OUTPUT PIPELINE TEST", flush=True)
    print("Copies only src/ + data/raw/ to a temp directory; existing results are untouched.", flush=True)
    print("=" * 88, flush=True)

    with tempfile.TemporaryDirectory(prefix="pv_rca_clean_test_") as tmp_dir_str:
        tmp_root = Path(tmp_dir_str) / "pv_rca"
        tmp_root.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source_root / "src", tmp_root / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copytree(source_root / "data" / "raw", tmp_root / "data" / "raw")

        run_pipeline(stages=PIPELINE_STAGES, project_root=tmp_root, from_stage=1)

        # Verify bit-for-bit parity of primary generated CSV/JSON/GraphML/PNG artifacts against workspace
        artifact_rels = [
            rel
            for stg in PIPELINE_STAGES
            for rel in stg.expected_outputs
            if rel.endswith((".csv", ".json", ".graphml", ".png"))
        ]
        mismatches = []
        for rel in artifact_rels:
            src_p = source_root / rel
            tmp_p = tmp_root / rel
            if not tmp_p.exists():
                mismatches.append((rel, "missing_in_temp"))
            elif rel == "results/diagnoses.json" and src_p.exists():
                # Normalize environment-dependent audit_file path inside diagnoses.json without mutating upstream logic
                src_j = json.loads(src_p.read_text(encoding="utf-8"))
                tmp_j = json.loads(tmp_p.read_text(encoding="utf-8"))
                for rec in src_j.get("diagnoses", []):
                    rec.get("stability_experiments_summary", {}).pop("audit_file", None)
                for rec in tmp_j.get("diagnoses", []):
                    rec.get("stability_experiments_summary", {}).pop("audit_file", None)
                if src_j != tmp_j:
                    mismatches.append((rel, "json_content_diff"))
            elif src_p.exists() and _sha256(src_p) != _sha256(tmp_p):
                mismatches.append((rel, "sha256_diff"))

        print("=" * 88, flush=True)
        print(f"CLEAN-RUN ARTIFACT PARITY CHECK: {len(artifact_rels) - len(mismatches)}/{len(artifact_rels)} exact matches (23 SHA-256 + path-normalized diagnoses.json)", flush=True)
        if mismatches:
            print(f"MISMATCHES: {mismatches}", file=sys.stderr, flush=True)
            raise RuntimeError(f"Clean-run parity mismatches: {mismatches}")
        print("CLEAN-OUTPUT TEST PASSED WITH 100% DETERMINISTIC PARITY.", flush=True)
        print("=" * 88, flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_all.py",
        description="PV-RCA End-to-End 12-Stage Pipeline Runner (Phase 1 -> Phase 2 -> Phase 3).",
        epilog="Note: Never auto-launches Streamlit. Run `streamlit run app.py` separately to inspect results.",
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Execute all 12 pipeline stages sequentially (default action when no inspection flags are given).",
    )
    parser.add_argument(
        "--from-stage",
        type=int,
        default=1,
        metavar="N",
        help="Start sequential execution from stage N (1..12, default=1).",
    )
    parser.add_argument(
        "--list-stages",
        action="store_true",
        help="Print the verified 12-stage dependency sequence and exit without executing.",
    )
    parser.add_argument(
        "--clean-test",
        action="store_true",
        help="Copy only raw data & scripts into an isolated temp directory, run from zero outputs, and verify SHA-256 parity.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.list_stages:
        print("PV-RCA Verified 12-Stage Pipeline Order:")
        for s in PIPELINE_STAGES:
            print(f"  [{s.stage_id:02d}] {s.script_rel:<24} - {s.name} ({len(s.expected_outputs)} expected outputs)")
        return 0
    if args.clean_test:
        return run_clean_sandbox_test(PROJECT_ROOT)
    # Default / --run-all execution
    return run_pipeline(stages=PIPELINE_STAGES, project_root=PROJECT_ROOT, from_stage=args.from_stage)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"PIPELINE HALTED: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
