"""Input validation and preprocessing matching training artifacts exactly."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    AGE_MAX,
    AGE_MIN,
    CATEGORY_OPTIONS,
    FEATURE_COLUMNS,
    LSTM_FEATURES_PER_TIMESTEP,
    LSTM_TIMESTEPS,
    SCENARIO_C_CATEGORY_OPTIONS,
    SUBJECT_COLUMNS_TARGET_ONLY,
)


def validate_student_input(raw_input: dict[str, Any]) -> tuple[bool, list[str], dict[str, Any]]:
    """Validate and normalize raw student input dictionary.

    Returns:
        (is_valid, error_messages, cleaned_input)
    """
    errors: list[str] = []
    cleaned: dict[str, Any] = {}

    # Check required fields
    for col in FEATURE_COLUMNS:
        if col not in raw_input or raw_input[col] is None or str(raw_input[col]).strip() == "":
            errors.append(f"Field '{col}' is required.")

    if errors:
        return False, errors, {}

    # Validate numeric Student Age
    try:
        age = float(raw_input["Student Age"])
        if np.isnan(age) or np.isinf(age):
            errors.append("Student Age must be a finite number.")
        elif not (AGE_MIN <= age <= AGE_MAX):
            errors.append(f"Student Age must be between {AGE_MIN} and {AGE_MAX}.")
        else:
            cleaned["Student Age"] = int(age) if age.is_integer() else round(age, 1)
    except (TypeError, ValueError):
        errors.append("Student Age must be a valid numeric value.")

    # Validate categorical fields against training categories
    for col, allowed_values in CATEGORY_OPTIONS.items():
        val = str(raw_input[col]).strip()
        if val not in allowed_values:
            errors.append(
                f"Invalid value '{val}' for '{col}'. Expected one of: {', '.join(allowed_values)}."
            )
        else:
            cleaned[col] = val

    return len(errors) == 0, errors, cleaned


def build_input_dataframe(cleaned_input: dict[str, Any]) -> pd.DataFrame:
    """Create a single-row DataFrame ordered strictly by `FEATURE_COLUMNS`."""
    row = {col: cleaned_input[col] for col in FEATURE_COLUMNS}
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def serialize_to_bert_text(cleaned_input: dict[str, Any]) -> str:
    """Serialize tabular student attributes to the exact BERT training format.

    Format from metadata.json:
        "column_name: value ; column_name: value in feature_columns order"
    """
    parts = [f"{col}: {cleaned_input[col]}" for col in FEATURE_COLUMNS]
    return " ; ".join(parts)


def preprocess_for_lstm(cleaned_input: dict[str, Any], preprocessor: Any) -> np.ndarray:
    """Apply saved ColumnTransformer and reshape to (1, timesteps, features)."""
    df = build_input_dataframe(cleaned_input)
    transformed = preprocessor.transform(df)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    arr = np.asarray(transformed, dtype=np.float32)

    expected_features = LSTM_TIMESTEPS * LSTM_FEATURES_PER_TIMESTEP
    if arr.shape[1] != expected_features:
        raise ValueError(
            f"Preprocessor returned {arr.shape[1]} features, "
            f"expected {expected_features} for LSTM shape (1, {LSTM_TIMESTEPS}, {LSTM_FEATURES_PER_TIMESTEP})."
        )
    return arr.reshape((arr.shape[0], LSTM_TIMESTEPS, LSTM_FEATURES_PER_TIMESTEP))


def validate_scenario_c_input(
    raw_input: dict[str, Any],
) -> tuple[bool, list[str], dict[str, Any]]:
    """Validate 5 demographic + 10 subject score inputs for Scenario C classification."""
    errors: list[str] = []
    cleaned: dict[str, Any] = {}

    required = FEATURE_COLUMNS + SUBJECT_COLUMNS_TARGET_ONLY
    for col in required:
        if col not in raw_input or raw_input[col] is None or str(raw_input[col]).strip() == "":
            errors.append(f"Field '{col}' is required.")
    if errors:
        return False, errors, {}

    try:
        age = float(raw_input["Student Age"])
        if np.isnan(age) or np.isinf(age) or not (AGE_MIN <= age <= AGE_MAX):
            errors.append(f"Student Age must be between {AGE_MIN} and {AGE_MAX}.")
        else:
            cleaned["Student Age"] = int(age) if age.is_integer() else round(age, 1)
    except (TypeError, ValueError):
        errors.append("Student Age must be a valid numeric value.")

    for col, allowed_values in SCENARIO_C_CATEGORY_OPTIONS.items():
        val = str(raw_input[col]).strip()
        if val not in allowed_values:
            errors.append(
                f"Invalid value '{val}' for '{col}'. Expected one of: {', '.join(allowed_values)}."
            )
        else:
            cleaned[col] = val

    for subj in SUBJECT_COLUMNS_TARGET_ONLY:
        try:
            score = float(raw_input[subj])
            if np.isnan(score) or np.isinf(score) or not (0.0 <= score <= 100.0):
                errors.append(f"{subj} must be between 0 and 100.")
            else:
                cleaned[subj] = float(score)
        except (TypeError, ValueError):
            errors.append(f"{subj} must be a valid numeric value.")

    return len(errors) == 0, errors, cleaned


def preprocess_for_lstm_scenario_c(
    cleaned_input: dict[str, Any],
    preprocessor: Any,
    feature_columns: list[str],
) -> np.ndarray:
    """Transform Scenario C input matching exact training column order -> (1, 28, 1)."""
    row = {col: cleaned_input[col] for col in feature_columns}
    df = pd.DataFrame([row], columns=feature_columns)
    transformed = preprocessor.transform(df)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    arr = np.asarray(transformed, dtype=np.float32)
    return arr.reshape((arr.shape[0], arr.shape[1], 1))
