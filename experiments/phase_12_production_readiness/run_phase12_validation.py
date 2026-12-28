"""PHASE 12A & 12B — Final Artifact Validation & Inference Consistency Audit.

Strictly read-only on `academic_performance_artifacts/`, `data/`, and production code.
Writes:
  - `experiments/phase_12_production_readiness/artifact_validation.json`
  - `experiments/phase_12_production_readiness/inference_consistency.json`
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")
if not os.environ.get("KERAS_HOME"):
    os.environ["KERAS_HOME"] = str(Path(tempfile.gettempdir()) / "edupredict_keras")

import keras
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ARTIFACTS_DIR,
    BERT_MAX_LENGTH,
    BERT_MODEL_DIR,
    CLASS_NAMES,
    FEATURE_COLUMNS,
    ID2LABEL,
    LABEL_MAPPING_PATH,
    LSTM_MODEL_PATH,
    LSTM_PREPROCESSOR_PATH,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_COMPARISON_PATH,
    load_json_file,
)
from src.model_loader import _ExactLSTMPreprocessor, _load_bert_uncached, _load_lstm_uncached
from src.prediction import run_prediction
from src.preprocessing import serialize_to_bert_text, validate_student_input

OUT_DIR = Path(__file__).resolve().parent


def sha256_prefix(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def inspect_file(path: Path) -> dict:
    if not path.exists():
        return {"file": path.name, "exists": False}
    return {
        "file": path.name,
        "exists": True,
        "size_bytes": int(path.stat().st_size),
        "size_mb": round(path.stat().st_size / (1024 * 1024), 4),
        "sha256_prefix": sha256_prefix(path),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metadata = load_json_file(METADATA_PATH)
    label_map = load_json_file(LABEL_MAPPING_PATH)
    metrics = load_json_file(METRICS_PATH)

    # Read actual LSTM input shape from keras zip config
    with zipfile.ZipFile(LSTM_MODEL_PATH) as zf:
        lstm_cfg = json.loads(zf.read("config.json").decode("utf-8"))
    lstm_input_shape = lstm_cfg["config"]["layers"][0]["config"]["batch_shape"]

    bert_cfg = load_json_file(BERT_MODEL_DIR / "config.json")

    artifact_validation = {
        "artifacts_dir": str(ARTIFACTS_DIR.relative_to(PROJECT_ROOT)),
        "files": {
            "lstm_model.keras": inspect_file(LSTM_MODEL_PATH),
            "lstm_preprocessor.joblib": inspect_file(LSTM_PREPROCESSOR_PATH),
            "label_mapping.json": inspect_file(LABEL_MAPPING_PATH),
            "metadata.json": inspect_file(METADATA_PATH),
            "metrics.json": inspect_file(METRICS_PATH),
            "model_comparison.csv": inspect_file(MODEL_COMPARISON_PATH),
            "bert_model": [
                inspect_file(BERT_MODEL_DIR / name)
                for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "training_args.bin")
            ],
        },
        "schema_checks": {
            "feature_columns": FEATURE_COLUMNS,
            "num_features": len(FEATURE_COLUMNS),
            "label_mapping_matches_0_1_2": ID2LABEL == {0: "Rendah", 1: "Sedang", 2: "Tinggi"},
            "bert_id2label_matches": bert_cfg.get("id2label") == {"0": "Rendah", "1": "Sedang", "2": "Tinggi"},
            "metadata_id2label_matches": metadata.get("id2label") == {"0": "Rendah", "1": "Sedang", "2": "Tinggi"},
            "lstm_actual_input_shape": lstm_input_shape,
            "bert_max_length": BERT_MAX_LENGTH,
            "official_metrics": metrics,
        },
        "label_mapping_raw": label_map,
    }

    with (OUT_DIR / "artifact_validation.json").open("w", encoding="utf-8") as fh:
        json.dump(artifact_validation, fh, indent=2)

    # PHASE 12B: Inference Consistency Audit
    test_inputs = [
        {"Student Age": 16, "Student year": "Year 10", "Father Degree": "Bachelor", "Mother Degree": "Master", "Education Type": "IB"},
        {"Student Age": 14, "Student year": "Year 9", "Father Degree": "High School", "Mother Degree": "High School", "Education Type": "IGCSE"},
        {"Student Age": 18, "Student year": "Year 12", "Father Degree": "PhD", "Mother Degree": "PhD", "Education Type": "Thanweya"},
    ]

    bert_bundle = _load_bert_uncached()
    lstm_bundle = _load_lstm_uncached()

    # Raw reference BERT
    raw_tok = AutoTokenizer.from_pretrained(str(BERT_MODEL_DIR))
    raw_bert = AutoModelForSequenceClassification.from_pretrained(str(BERT_MODEL_DIR))
    raw_bert.eval()

    # Raw reference LSTM
    raw_lstm = keras.models.load_model(LSTM_MODEL_PATH, compile=False)
    exact_pre = _ExactLSTMPreprocessor()

    bert_checks = []
    lstm_checks = []
    all_pass = True

    import pandas as pd

    for idx, sample in enumerate(test_inputs):
        ok_in, errs, cleaned = validate_student_input(sample)
        assert ok_in, f"Unexpected validation failure: {errs}"

        # BERT parity
        ref_text = serialize_to_bert_text(cleaned)
        enc = raw_tok(ref_text, return_tensors="pt", max_length=BERT_MAX_LENGTH, truncation=True, padding=True)
        with torch.no_grad():
            ref_b_probs = torch.softmax(raw_bert(**enc).logits, dim=-1)[0].numpy()
        app_b = run_prediction(sample, bert_bundle)
        app_b_probs = np.array([app_b.probabilities[c] for c in CLASS_NAMES])
        b_diff = float(np.max(np.abs(ref_b_probs - app_b_probs)))
        b_sum = float(app_b_probs.sum())
        b_ok = (b_diff < 1e-6) and (abs(b_sum - 1.0) < 1e-5) and (not np.isnan(app_b_probs).any()) and (not np.isinf(app_b_probs).any()) and (int(np.argmax(app_b_probs)) == app_b.predicted_id)
        if not b_ok:
            all_pass = False
        bert_checks.append(
            {
                "sample_index": idx,
                "serialized_text": ref_text,
                "token_count": int(enc["input_ids"].shape[1]),
                "attention_mask_sum": int(enc["attention_mask"].sum().item()),
                "raw_probs": [round(float(x), 7) for x in ref_b_probs],
                "app_probs": [round(float(x), 7) for x in app_b_probs],
                "max_abs_diff": b_diff,
                "prob_sum": round(b_sum, 7),
                "predicted_id": app_b.predicted_id,
                "predicted_label": app_b.predicted_label,
                "argmax_matches": int(np.argmax(app_b_probs)) == app_b.predicted_id,
                "pass": b_ok,
            }
        )

        # LSTM parity
        x_raw = exact_pre.transform(pd.DataFrame([cleaned])).reshape((1, 16, 1))
        ref_l_probs = raw_lstm.predict(x_raw, verbose=0)[0]
        app_l = run_prediction(sample, lstm_bundle)
        app_l_probs = np.array([app_l.probabilities[c] for c in CLASS_NAMES])
        l_diff = float(np.max(np.abs(ref_l_probs - app_l_probs)))
        l_sum = float(app_l_probs.sum())
        l_ok = (l_diff < 1e-6) and (abs(l_sum - 1.0) < 1e-5) and (not np.isnan(app_l_probs).any()) and (not np.isinf(app_l_probs).any()) and (int(np.argmax(app_l_probs)) == app_l.predicted_id)
        if not l_ok:
            all_pass = False
        lstm_checks.append(
            {
                "sample_index": idx,
                "input_shape": list(x_raw.shape),
                "raw_probs": [round(float(x), 7) for x in ref_l_probs],
                "app_probs": [round(float(x), 7) for x in app_l_probs],
                "max_abs_diff": l_diff,
                "prob_sum": round(l_sum, 7),
                "predicted_id": app_l.predicted_id,
                "predicted_label": app_l.predicted_label,
                "argmax_matches": int(np.argmax(app_l_probs)) == app_l.predicted_id,
                "pass": l_ok,
            }
        )

    # Check invalid input error handling
    invalid_ok, invalid_errs, _ = validate_student_input({"Student Age": 99, "Student year": "Year 99", "Father Degree": "PhD", "Mother Degree": "PhD", "Education Type": "IB"})

    consistency = {
        "all_checks_pass": all_pass and (not invalid_ok),
        "bert_source": bert_bundle.source,
        "lstm_source": lstm_bundle.source,
        "bert_checks": bert_checks,
        "lstm_checks": lstm_checks,
        "invalid_input_rejected": not invalid_ok,
        "invalid_input_errors": invalid_errs,
    }
    with (OUT_DIR / "inference_consistency.json").open("w", encoding="utf-8") as fh:
        json.dump(consistency, fh, indent=2)

    print("ALL CHECKS PASS:", consistency["all_checks_pass"])
    print("LSTM actual input shape:", lstm_input_shape)
    print("BERT max diff:", max(c["max_abs_diff"] for c in bert_checks))
    print("LSTM max diff:", max(c["max_abs_diff"] for c in lstm_checks))
    print("BERT independent of LSTM:", bert_bundle.available)


if __name__ == "__main__":
    main()
