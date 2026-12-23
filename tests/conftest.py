"""Shared fixtures for PV-RCA automated validation suite."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def merged_df(project_root: Path) -> pd.DataFrame:
    return pd.read_csv(project_root / "data" / "clean" / "plant1_merged.csv", parse_dates=["timestamp"])


@pytest.fixture(scope="session")
def agg_df(project_root: Path) -> pd.DataFrame:
    return pd.read_csv(project_root / "data" / "clean" / "plant1_aggregated.csv", parse_dates=["timestamp"])


@pytest.fixture(scope="session")
def features_df(project_root: Path) -> pd.DataFrame:
    return pd.read_csv(project_root / "data" / "clean" / "features.csv", parse_dates=["timestamp"])


@pytest.fixture(scope="session")
def clean_flags_df(project_root: Path) -> pd.DataFrame:
    return pd.read_csv(project_root / "data" / "clean" / "detector_flags.csv", parse_dates=["timestamp"])


@pytest.fixture(scope="session")
def clean_events_df(project_root: Path) -> pd.DataFrame:
    return pd.read_csv(project_root / "data" / "clean" / "events.csv", parse_dates=["start_time", "end_time"])


@pytest.fixture(scope="session")
def injected_flags_df(project_root: Path) -> pd.DataFrame:
    return pd.read_csv(project_root / "data" / "injected" / "injected_detector_flags.csv", parse_dates=["timestamp"])


@pytest.fixture(scope="session")
def injected_events_df(project_root: Path) -> pd.DataFrame:
    return pd.read_csv(project_root / "data" / "injected" / "injected_events.csv", parse_dates=["start_time", "end_time"])


@pytest.fixture(scope="session")
def labels_df(project_root: Path) -> pd.DataFrame:
    return pd.read_csv(project_root / "data" / "injected" / "test_set_labels.csv", parse_dates=["start_time", "end_time"])


@pytest.fixture(scope="session")
def ranked_causes_df(project_root: Path) -> pd.DataFrame:
    return pd.read_csv(project_root / "results" / "ranked_causes.csv")


@pytest.fixture(scope="session")
def diagnoses_payload(project_root: Path) -> dict:
    return json.loads((project_root / "results" / "diagnoses.json").read_text(encoding="utf-8"))
