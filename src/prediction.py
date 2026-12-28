"""Inference pipeline for BERT and LSTM returning standardized prediction results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.config import BERT_MAX_LENGTH, CLASS_NAMES, ID2LABEL, SUBJECT_COLUMNS_TARGET_ONLY
from src.model_loader import ModelBundle
from src.preprocessing import (
    preprocess_for_lstm,
    preprocess_for_lstm_scenario_c,
    serialize_to_bert_text,
    validate_scenario_c_input,
    validate_student_input,
)


@dataclass
class PredictionResult:
    """Standardized output produced by either BERT or LSTM inference."""

    model_name: str
    predicted_id: int
    predicted_label: str
    probabilities: dict[str, float]
    max_probability: float
    serialized_input: str
    raw_input: dict[str, Any]
    note: str


def predict_proba_bert_texts(texts: list[str], bundle: ModelBundle) -> np.ndarray:
    """Batch predict class probabilities for serialized student text strings."""
    if not bundle.available or bundle.model is None or bundle.tokenizer is None:
        raise RuntimeError(bundle.error_message or "BERT model is unavailable.")

    import torch

    inputs = bundle.tokenizer(
        texts,
        return_tensors="pt",
        max_length=BERT_MAX_LENGTH,
        truncation=True,
        padding=True,
    )
    with torch.no_grad():
        logits = bundle.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
    return probs


def predict_proba_lstm_batch(cleaned_rows: list[dict[str, Any]], bundle: ModelBundle) -> np.ndarray:
    """Batch predict class probabilities for a list of validated student dicts."""
    if not bundle.available or bundle.model is None or bundle.preprocessor is None:
        raise RuntimeError(bundle.error_message or "LSTM model is unavailable.")

    batches = [preprocess_for_lstm(row, bundle.preprocessor) for row in cleaned_rows]
    x = np.concatenate(batches, axis=0)
    probs = bundle.model.predict(x, verbose=0)
    return np.asarray(probs, dtype=np.float64)


def run_prediction(raw_input: dict[str, Any], bundle: ModelBundle) -> PredictionResult:
    """Validate input and execute inference with the selected model bundle."""
    is_valid, errors, cleaned = validate_student_input(raw_input)
    if not is_valid:
        raise ValueError(" ".join(errors))

    if not bundle.available:
        raise RuntimeError(bundle.error_message or f"{bundle.name} model is not available.")

    text_repr = serialize_to_bert_text(cleaned)

    if bundle.name == "BERT":
        probs_vec = predict_proba_bert_texts([text_repr], bundle)[0]
        note = (
            "Raw softmax output from BertForSequenceClassification. "
            "Treat as uncalibrated model score, not a guaranteed probability."
        )
    elif bundle.name == "LSTM":
        probs_vec = predict_proba_lstm_batch([cleaned], bundle)[0]
        note = (
            "Raw softmax output from Keras Sequential LSTM. "
            "Treat as uncalibrated model score, not a guaranteed probability."
        )
    else:
        raise ValueError(f"Unsupported model name: {bundle.name}")

    probs_dict = {ID2LABEL[i]: float(probs_vec[i]) for i in range(len(CLASS_NAMES))}
    pred_id = int(np.argmax(probs_vec))
    pred_label = ID2LABEL[pred_id]

    return PredictionResult(
        model_name=bundle.name,
        predicted_id=pred_id,
        predicted_label=pred_label,
        probabilities=probs_dict,
        max_probability=float(probs_vec[pred_id]),
        serialized_input=text_repr,
        raw_input=cleaned,
        note=note,
    )


def run_scenario_c_classification(raw_input: dict[str, Any], bundle: ModelBundle) -> PredictionResult:
    """Validate and run Phase 10 Scenario C target-derived academic classification."""
    is_valid, errors, cleaned = validate_scenario_c_input(raw_input)
    if not is_valid:
        raise ValueError(" ".join(errors))
    if not bundle.available or bundle.model is None or not isinstance(bundle.preprocessor, dict):
        raise RuntimeError(bundle.error_message or "Scenario C LSTM model is not available.")

    transformer = bundle.preprocessor["transformer"]
    thresholds_cfg = bundle.preprocessor["thresholds"]
    feature_cols = thresholds_cfg["feature_columns"]
    x = preprocess_for_lstm_scenario_c(cleaned, transformer, feature_cols)
    probs_vec = np.asarray(bundle.model.predict(x, verbose=0), dtype=np.float64)[0]

    probs_dict = {ID2LABEL[i]: float(probs_vec[i]) for i in range(len(CLASS_NAMES))}
    pred_id = int(np.argmax(probs_vec))
    pred_label = ID2LABEL[pred_id]
    avg_score = float(np.mean([cleaned[c] for c in SUBJECT_COLUMNS_TARGET_ONLY]))
    q33 = float(thresholds_cfg.get("q33", 0.0))
    q67 = float(thresholds_cfg.get("q67", 0.0))

    summary_str = " ; ".join(f"{col}: {cleaned[col]}" for col in feature_cols)
    note = (
        f"Target-derived Academic Classification (Phase 10 Scenario C). "
        f"Mean Subject_1–10 = {avg_score:.2f} (train-derived tertiles: q33={q33:.2f}, q67={q67:.2f}). "
        "NOT an independent forecast."
    )
    return PredictionResult(
        model_name="Optimized LSTM (Scenario C)",
        predicted_id=pred_id,
        predicted_label=pred_label,
        probabilities=probs_dict,
        max_probability=float(probs_vec[pred_id]),
        serialized_input=summary_str,
        raw_input=cleaned,
        note=note,
    )
