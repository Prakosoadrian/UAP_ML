"""Dataset loading and basic diagnostics for Dataset Explorer (no dummy data)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    DEFAULT_DATASET_PATH,
    FEATURE_COLUMNS,
    SUBJECT_COLUMNS_TARGET_ONLY,
)


def load_dataset_from_path(file_path: str | Path) -> tuple[pd.DataFrame | None, str]:
    """Load a CSV dataset from a local path if it exists."""
    if not file_path:
        return None, "No dataset path provided."
    path = Path(file_path)
    if not path.exists():
        return None, f"Dataset file not found: {path}"
    if path.suffix.lower() != ".csv":
        return None, "Only CSV dataset files are supported."
    try:
        df = pd.read_csv(path)
        return df, ""
    except Exception as exc:
        return None, f"Failed to read CSV file: {exc}"


def load_dataset_from_upload(uploaded_file: Any) -> tuple[pd.DataFrame | None, str]:
    """Load a CSV dataset from a Streamlit UploadedFile object."""
    try:
        df = pd.read_csv(uploaded_file)
        return df, ""
    except Exception as exc:
        return None, f"Failed to parse uploaded CSV: {exc}"


def get_default_dataset_path() -> str:
    """Return configured default dataset path, or auto-detect a CSV inside `data/`."""
    if DEFAULT_DATASET_PATH:
        return DEFAULT_DATASET_PATH
    data_dir = Path(__file__).resolve().parent.parent / "data"
    preferred = data_dir / "egypt_education_dataset.csv"
    if preferred.exists():
        return str(Path("data") / preferred.name)
    if data_dir.exists():
        csv_files = sorted(data_dir.glob("*.csv"))
        if csv_files:
            return str(Path("data") / csv_files[0].name)
    return ""


def compute_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute factual summary statistics from a loaded DataFrame."""
    present_features = [c for c in FEATURE_COLUMNS if c in df.columns]
    present_subjects = [c for c in SUBJECT_COLUMNS_TARGET_ONLY if c in df.columns]
    missing_counts = df.isna().sum()
    missing_df = pd.DataFrame(
        {
            "Column": missing_counts.index,
            "Missing Count": missing_counts.values,
            "Missing (%)": (missing_counts.values / max(len(df), 1) * 100).round(2),
            "Dtype": [str(df[c].dtype) for c in missing_counts.index],
        }
    )
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing": int(missing_counts.sum()),
        "present_features": present_features,
        "present_subjects": present_subjects,
        "missing_df": missing_df,
    }


def derive_performance_tertiles(df: pd.DataFrame) -> pd.Series | None:
    """Compute tertile target labels (Rendah, Sedang, Tinggi) if all 10 subjects exist."""
    if not all(c in df.columns for c in SUBJECT_COLUMNS_TARGET_ONLY):
        return None
    avg_score = df[SUBJECT_COLUMNS_TARGET_ONLY].mean(axis=1)
    try:
        return pd.qcut(avg_score, q=3, labels=["Rendah", "Sedang", "Tinggi"])
    except ValueError:
        ranked = avg_score.rank(method="first")
        return pd.qcut(ranked, q=3, labels=["Rendah", "Sedang", "Tinggi"])
