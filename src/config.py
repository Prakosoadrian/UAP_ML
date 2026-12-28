"""Core configuration and metadata resolution for EduPredict AI."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# Project root (independent of OS / current working directory)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


def _resolve_artifacts_dir() -> Path:
    """Resolve the directory holding actual model artifacts.

    Handles both flat (`academic_performance_artifacts/`) and nested
    (`academic_performance_artifacts/academic_performance_artifacts/`) layouts,
    plus an optional `EDUPREDICT_ARTIFACTS_DIR` environment override.
    """
    env_override = os.getenv("EDUPREDICT_ARTIFACTS_DIR")
    if env_override:
        candidate = Path(env_override)
        if candidate.exists():
            return candidate

    candidates = [
        PROJECT_ROOT / "academic_performance_artifacts",
        PROJECT_ROOT / "academic_performance_artifacts" / "academic_performance_artifacts",
    ]
    for path in candidates:
        if (path / "metadata.json").exists():
            return path
    return candidates[0]


ARTIFACTS_DIR: Path = _resolve_artifacts_dir()

# Artifact file paths
METADATA_PATH: Path = ARTIFACTS_DIR / "metadata.json"
LABEL_MAPPING_PATH: Path = ARTIFACTS_DIR / "label_mapping.json"
METRICS_PATH: Path = ARTIFACTS_DIR / "metrics.json"
MODEL_COMPARISON_PATH: Path = ARTIFACTS_DIR / "model_comparison.csv"
LSTM_MODEL_PATH: Path = ARTIFACTS_DIR / "lstm_model.keras"
LSTM_PREPROCESSOR_PATH: Path = ARTIFACTS_DIR / "lstm_preprocessor.joblib"
BERT_MODEL_DIR: Path = ARTIFACTS_DIR / "bert_model"

def _read_env_or_secret(key: str, default: str = "") -> str:
    """Read configuration from environment variables or Streamlit secrets."""
    val = os.getenv(key)
    if val is not None and val.strip():
        return val.strip()
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


# Optional Hugging Face Hub repository ID for remote BERT weights (e.g. "username/edupredict-bert")
HF_BERT_REPO_ID: str = _read_env_or_secret("EDUPREDICT_HF_BERT_REPO")

# Optional default local dataset path (user may override via env, secrets, or UI upload)
DEFAULT_DATASET_PATH: str = _read_env_or_secret("EDUPREDICT_DATASET_PATH")


def load_json_file(path: Path, default: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load a JSON file safely, returning `default` if missing or invalid."""
    if not path.exists():
        return dict(default or {})
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


METADATA: dict[str, Any] = load_json_file(METADATA_PATH)
LABEL_MAPPING: dict[str, Any] = load_json_file(
    LABEL_MAPPING_PATH,
    default={
        "label2id": {"Rendah": 0, "Sedang": 1, "Tinggi": 2},
        "id2label": {"0": "Rendah", "1": "Sedang", "2": "Tinggi"},
    },
)

# Canonical feature schema (derived strictly from metadata.json)
FEATURE_COLUMNS: list[str] = METADATA.get(
    "feature_columns",
    ["Student Age", "Student year", "Father Degree", "Mother Degree", "Education Type"],
)
NUMERIC_COLUMNS: list[str] = METADATA.get("numeric_columns", ["Student Age"])
CATEGORICAL_COLUMNS: list[str] = METADATA.get(
    "categorical_columns",
    ["Student year", "Father Degree", "Mother Degree", "Education Type"],
)
SUBJECT_COLUMNS_TARGET_ONLY: list[str] = METADATA.get(
    "subject_columns_used_for_target_only",
    [f"Subject_{i}" for i in range(1, 11)],
)

# Canonical label ordering (matching label_mapping.json & bert_model/config.json)
ID2LABEL: dict[int, str] = {int(k): str(v) for k, v in LABEL_MAPPING.get("id2label", {}).items()}
LABEL2ID: dict[str, int] = {str(k): int(v) for k, v in LABEL_MAPPING.get("label2id", {}).items()}
CLASS_NAMES: list[str] = [ID2LABEL[i] for i in sorted(ID2LABEL.keys())]

# English gloss for bilingual presentation without altering original labels
LABEL_DISPLAY: dict[str, str] = {
    "Rendah": "Rendah (Low)",
    "Sedang": "Sedang (Medium)",
    "Tinggi": "Tinggi (High)",
}

LABEL_COLORS: dict[str, str] = {
    "Rendah": "#C94A4A",
    "Sedang": "#C98A2E",
    "Tinggi": "#2E8B63",
}

# Verified categorical options from saved lstm_preprocessor.joblib OneHotEncoder
CATEGORY_OPTIONS: dict[str, list[str]] = {
    "Student year": ["Year 9", "Year 10", "Year 11", "Year 12"],
    "Father Degree": ["High School", "Bachelor", "Master", "PhD"],
    "Mother Degree": ["High School", "Bachelor", "Master", "PhD"],
    "Education Type": ["IB", "IGCSE", "Thanweya"],
}

AGE_MIN: int = 12
AGE_MAX: int = 22
AGE_DEFAULT: int = 16

BERT_MAX_LENGTH: int = int(METADATA.get("bert_max_length", 128))
LSTM_TIMESTEPS: int = int(METADATA.get("lstm_input_timesteps", 16))
LSTM_FEATURES_PER_TIMESTEP: int = int(METADATA.get("lstm_input_features_per_timestep", 1))
RANDOM_SEED: int = int(METADATA.get("random_seed", 42))

# Brand identity constants
BRAND_NAME: str = "EduPredict AI"
BRAND_TAGLINE: str = "Academic Performance Intelligence"
PALETTE: dict[str, str] = {
    "navy": "#142B4A",
    "blue": "#3575C9",
    "cyan": "#55B8C5",
    "bg": "#F7F9FC",
    "surface": "#FFFFFF",
    "border": "#E3E8F0",
    "text": "#263445",
    "muted": "#5C6B7E",
    "success": "#2E8B63",
    "warning": "#C98A2E",
    "danger": "#C94A4A",
}

DISCLAIMER_TEXT: str = (
    "Predictions are machine learning estimates based solely on student demographic and "
    "educational background attributes. They should be used as supplementary information, "
    "not as the sole basis for academic decisions."
)

# Dataset split recorded from experimental protocol
DATA_SPLIT: dict[str, int] = {
    "Training": 70,
    "Validation": 15,
    "Testing": 15,
}

# Phase 10 Scenario C — Academic Classification (Target-Derived Classification, separate from original artifacts)
SCENARIO_C_LSTM_DIR: Path = (
    PROJECT_ROOT / "experiments" / "phase_10_optimization" / "optimized_models" / "lstm"
)
SCENARIO_C_MODEL_PATH: Path = SCENARIO_C_LSTM_DIR / "scenario_C_full_academic_lstm.keras"
SCENARIO_C_PREPROCESSOR_PATH: Path = SCENARIO_C_LSTM_DIR / "scenario_C_full_academic_preprocessor.joblib"
SCENARIO_C_THRESHOLDS_PATH: Path = SCENARIO_C_LSTM_DIR / "scenario_C_full_academic_thresholds.json"
SCENARIO_C_METRICS_PATH: Path = (
    PROJECT_ROOT / "experiments" / "phase_10_optimization" / "scenario_C_full_academic" / "metrics.json"
)
SCENARIO_C_CATEGORY_OPTIONS: dict[str, list[str]] = {
    "Student year": ["Year 9", "Year 10", "Year 11", "Year 12"],
    "Father Degree": ["High School", "Bachelor", "Master", "PhD", "Unknown"],
    "Mother Degree": ["High School", "Bachelor", "Master", "PhD", "Unknown"],
    "Education Type": ["IB", "IGCSE", "Thanweya"],
}
