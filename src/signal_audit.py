"""Cached loaders for separate Data Signal Audit & Optimization Experiment files.

Reads strictly from `experiments/model_optimization/`.
Never touches `academic_performance_artifacts/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import PROJECT_ROOT

EXPERIMENTS_DIR: Path = PROJECT_ROOT / "experiments" / "model_optimization"

AUDIT_JSON_PATH: Path = EXPERIMENTS_DIR / "data_signal_audit.json"
CORR_CSV_PATH: Path = EXPERIMENTS_DIR / "correlation_matrix.csv"
CV_CSV_PATH: Path = EXPERIMENTS_DIR / "cv_results.csv"
CM_JSON_PATH: Path = EXPERIMENTS_DIR / "confusion_matrices.json"
PERM_JSON_PATH: Path = EXPERIMENTS_DIR / "permutation_tests.json"


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_audit_json_uncached() -> dict[str, Any] | None:
    return _load_json(AUDIT_JSON_PATH)


def _load_corr_matrix_uncached() -> pd.DataFrame:
    if not CORR_CSV_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(CORR_CSV_PATH, index_col=0)


def _load_cv_results_uncached() -> pd.DataFrame:
    if not CV_CSV_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(CV_CSV_PATH)


def _load_confusion_matrices_uncached() -> dict[str, Any] | None:
    return _load_json(CM_JSON_PATH)


def _load_permutation_tests_uncached() -> dict[str, Any] | None:
    return _load_json(PERM_JSON_PATH)


def _make_cached_loaders():
    """Wrap experiment file readers in st.cache_data when Streamlit is available."""
    try:
        import streamlit as st

        @st.cache_data(show_spinner=False)
        def load_data_signal_audit() -> dict[str, Any] | None:
            return _load_audit_json_uncached()

        @st.cache_data(show_spinner=False)
        def load_correlation_matrix() -> pd.DataFrame:
            return _load_corr_matrix_uncached()

        @st.cache_data(show_spinner=False)
        def load_cv_results() -> pd.DataFrame:
            return _load_cv_results_uncached()

        @st.cache_data(show_spinner=False)
        def load_confusion_matrices() -> dict[str, Any] | None:
            return _load_confusion_matrices_uncached()

        @st.cache_data(show_spinner=False)
        def load_permutation_tests() -> dict[str, Any] | None:
            return _load_permutation_tests_uncached()

        return (
            load_data_signal_audit,
            load_correlation_matrix,
            load_cv_results,
            load_confusion_matrices,
            load_permutation_tests,
        )
    except Exception:
        return (
            _load_audit_json_uncached,
            _load_corr_matrix_uncached,
            _load_cv_results_uncached,
            _load_confusion_matrices_uncached,
            _load_permutation_tests_uncached,
        )


(
    load_data_signal_audit,
    load_correlation_matrix,
    load_cv_results,
    load_confusion_matrices,
    load_permutation_tests,
) = _make_cached_loaders()


def get_raw_column_count(audit: dict[str, Any]) -> int:
    """Return raw dataset column count derived from `missing_summary` keys."""
    missing_summary = audit.get("missing_summary")
    if isinstance(missing_summary, dict) and missing_summary:
        return len(missing_summary)
    return int(audit.get("columns", 0))
